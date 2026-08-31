"""
SIRTGP and RTGP models with logit link via Pólya-Gamma (PG) data augmentation.

Likelihood:  y_i | mu_i ~ Bernoulli(sigmoid(mu_i))
Augmented:   y_i - 1/2 = mu_i * omega_i + eps_i,  omega_i ~ PG(1, mu_i)
where        mu_i = SR_i + S0_i + beta0

SR_i = sum_{t,k} beta_{tk} * thresh_beta_{tk} * X_{i,k,t} / (T*K)   (EEG signal term)
S0_i = X0_i @ (eta * thresh_eta) / V                                  (interaction term)

Thresholding uses the RTGP rule: thresh(x, w) = 1 if |x| > w else 0.

R packages required: pgdraw (for PG sampling), truncnorm (for truncated-Normal proposals).
"""

import torch
from tqdm import tqdm
import numpy as np
import rpy2
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects import numpy2ri, default_converter, conversion
from model.helper import log1pexp

# Configure rpy2 so that R arrays are automatically converted to/from NumPy.
numpy_converter = conversion.Converter('numpy converter')
numpy_converter += numpy2ri.converter
conversion.set_conversion(numpy_converter + default_converter)

pgdraw      = importr('pgdraw')
pgdraw_f    = rpy2.robjects.r['pgdraw']     # pgdraw(b, c) -> PG(b, c) samples
truncnorm_r = importr("truncnorm")
r_truncnorm = ro.r["rtruncnorm"]            # rtruncnorm(n, a, b, mean, sd)


def get_basis(V, d, poly_degree, a, b):
    """Load pre-computed GP basis matrix B and eigenvalues lambda from disk.

    B      : (T, L) orthonormal basis (QR-orthogonalized)
    lamb   : (L,)   GP eigenvalues
    B_lamb : (T, L) = B @ diag(sqrt(lamb)), used as the effective design matrix for e.

    Note: beta = B_lamb @ e, NOT B @ e, because e lives in the scaled eigenbasis.
    """
    Xmat = np.loadtxt(f"data/rtgp_basis_a{a}_b{b}_deg{poly_degree}_T{V}.dat", delimiter=' ')
    lamb = np.loadtxt(f"data/rtgp_lambda_a{a}_b{b}_deg{poly_degree}_T{V}.dat", delimiter=' ')
    Xmat = torch.from_numpy(Xmat).float()
    Xmat, _ = torch.linalg.qr(Xmat)
    lamb = torch.from_numpy(lamb).float().squeeze(-1)
    return Xmat, lamb


class SIRTGP_logit:
    """SIRTGP / RTGP model with logit link.

    Use fit_si() for the full SIRTGP (includes EEG signal + channel interaction terms).
    Use fit_s()  for RTGP (signal only; interaction weight w2 is fixed at 0).

    Parameters
    ----------
    Y            : (N,) binary response tensor
    X            : (N, K, T) EEG trial tensor
    X0           : (N, V) pairwise-channel interaction features
    poly_degree  : GP polynomial degree for the basis
    a, b         : GP kernel hyperparameters
    init_*       : optional warm-start tensors (used when resuming from checkpoint)
    xisq         : fixed spike-and-slab variance (default 1); not updated when second_burnin=0
    first_burnin : number of burn-in iterations before xisq annealing starts
    second_burnin: number of iterations over which xisq is annealed; set 0 to fix xisq
    thin         : thinning factor for MCMC sample storage
    mcmc_sample  : number of post-burn-in samples to store
    """

    def __init__(self, Y, X, X0,
                 poly_degree=10, a=0.1, b=1,
                 init_e=None, init_beta0=None, init_beta_hat=None,
                 init_eta=None, init_eta_hat=None,
                 init_w1=None, init_w2=None, init_sigma2_eta=None,
                 init_omega=None,
                 xisq=torch.ones(1),
                 grid_step=10,
                 first_burnin=100, second_burnin=100,
                 thin=1, mcmc_sample=100):

        self.y  = Y   # (N,) binary
        self.X  = X   # (N, K, T)
        self.X0 = X0  # (N, V)
        self.N  = X.shape[0]
        self.K  = X.shape[1]
        self.T  = X.shape[2]

        self.B, self.lamb = get_basis(V=int(self.T), d=1, poly_degree=poly_degree, a=a, b=b)
        # B_lamb is the effective basis: beta = B_lamb @ e
        self.B_lamb = self.B @ torch.diag(self.lamb.sqrt())
        self.L  = self.B.shape[1]

        self.ns1 = self.T * self.K            # normalization for signal term
        self.ns2 = int(self.K * (self.K - 1) / 2)  # normalization for interaction term
        self.V   = self.ns2

        if self.X0.shape[0] == self.V:        # ensure X0 is (N, V)
            self.X0 = self.X0.T

        self.one_num  = int(self.y.sum())
        self.zero_num = int(self.N - self.one_num)
        self.y_one    = (self.y == 1)
        self.y_zero   = (self.y == 0)

        self.a_sig_eta = 0.0001
        self.b_sig_eta = 0.0001

        # Grid for discrete w1/w2 posterior
        self.M = grid_step
        self.w_log_prior = torch.log(torch.ones(self.M) / self.M)
        self.w_log_post  = torch.zeros(self.M)

        # MCMC schedule
        self.first_burnin   = first_burnin
        self.second_burnin  = second_burnin
        self.mcmc_burnin    = first_burnin + second_burnin
        self.mcmc_thinning  = thin
        self.mcmc_sample    = mcmc_sample
        self.total_iter     = self.mcmc_burnin + self.mcmc_sample * thin

        if self.second_burnin > 0:
            self.xisq_vec = torch.linspace(xisq.item(), 0.0001, steps=second_burnin // 50)
            self.xisq_vec = torch.repeat_interleave(self.xisq_vec, repeats=50)
            self.xisq = self.xisq_vec[0]
        else:
            self.xisq = xisq   # fixed; update_xisq() is never called

        self.sigma2_e = 10000  # diffuse prior on GP coefficients e

        # --- Default initializations ---
        if init_e        is None: init_e        = torch.randn(self.L, self.K)
        if init_beta_hat is None: init_beta_hat = torch.randn(self.T, self.K)
        if init_eta      is None: init_eta      = torch.randn(self.V)
        if init_eta_hat  is None: init_eta_hat  = torch.randn(self.V)
        if init_w1       is None: init_w1       = torch.zeros(1)
        if init_w2       is None: init_w2       = torch.zeros(1)
        if init_sigma2_eta is None: init_sigma2_eta = torch.ones(1)
        if init_beta0    is None: init_beta0    = torch.zeros(1)

        self.e           = init_e
        # beta = B_lamb @ e  (NOT B @ e — e lives in the scaled eigenbasis)
        self.beta        = self.B_lamb @ self.e
        self.beta_hat    = init_beta_hat
        self.eta         = init_eta
        self.eta_hat     = init_eta_hat
        self.w1          = init_w1
        self.w2          = init_w2
        self.sigma2_eta  = init_sigma2_eta
        self.beta0       = init_beta0
        self.sigma2_beta0 = torch.ones(1)

        self.thresh_beta = self.RTGP_thresh(self.beta_hat, self.w1)
        self.thresh_eta  = self.RTGP_thresh(self.eta_hat,  self.w2)
        self.SR = self.update_SR()
        self.S0 = self.update_S0()

        if init_omega is None: init_omega = torch.randn(self.N)
        self.omega = init_omega

        self.loglik_y       = torch.zeros(self.total_iter)
        self.accept_rate_vec = torch.zeros(self.total_iter)

        self.make_mcmc_samples()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def RTGP_thresh(self, x, nu):
        """Hard threshold: 1 if |x| > nu else 0."""
        return (torch.abs(x) > nu) * 1

    def update_SR(self):
        """Signal contribution: sum_{t,k} beta_{tk} * thresh_{tk} * X_{i,k,t} / ns1."""
        return torch.einsum('tk,nkt->n', self.beta * self.thresh_beta, self.X) / self.ns1

    def update_S0(self):
        """Interaction contribution: X0_i @ (eta * thresh_eta) / ns2."""
        return self.X0 @ (self.eta * self.thresh_eta) / self.ns2

    # ------------------------------------------------------------------
    # MCMC samplers
    # ------------------------------------------------------------------

    def update_omega(self):
        """Sample PG auxiliary variable omega_i ~ PG(1, mu_i) via R pgdraw."""
        zz = self.SR + self.S0 + self.beta0
        # pgdraw_f returns an R FloatVector; np.asarray converts it before torch.from_numpy
        self.omega = torch.from_numpy(
            np.asarray(pgdraw_f(1, ro.FloatVector(zz.numpy())))
        ).float()

    def update_e(self):
        """Sample GP coefficients e via Gibbs (conjugate Normal full conditional)."""
        temp = self.SR + self.S0 + self.beta0
        # B_thresh_X[n, l, k] = B_lamb[t, l] * thresh_beta[t, k] * X[n, k, t] / ns1
        self.B_thresh_X = torch.einsum(
            'tl,nkt->nlk', self.B_lamb,
            self.thresh_beta.t()[None, :, :] * self.X
        ) / self.ns1
        beta_res = self.beta_hat - self.beta
        for k in range(self.K):
            for l in range(self.L):
                beta_res[:, k]  += self.B_lamb[:, l] * self.e[l, k]
                temp            -= self.B_thresh_X[:, l, k] * self.e[l, k]
                sig2 = 1 / (
                    torch.sum((self.B_thresh_X[:, l, k] ** 2) * self.omega)
                    + 1 / self.sigma2_e
                    + torch.sum((self.B_lamb[:, l] ** 2)) / self.xisq
                )
                mu = sig2 * (
                    torch.sum((self.y - 0.5 - temp * self.omega) * self.B_thresh_X[:, l, k])
                    + torch.sum(self.B_lamb[:, l] * beta_res[:, k] / self.xisq)
                )
                self.e[l, k]   = torch.randn(1) * sig2.sqrt() + mu
                beta_res[:, k] -= self.B_lamb[:, l] * self.e[l, k]
                temp           += self.B_thresh_X[:, l, k] * self.e[l, k]
        self.beta = self.B_lamb @ self.e
        self.SR   = self.update_SR()

    def update_beta_hat(self):
        """Sample beta_hat via mixture of truncated Normals (spike-and-slab)."""
        temp = self.SR + self.S0 + self.beta0
        xi   = self.xisq.sqrt().item()
        thresh = self.w1.item()

        if self.w1 > 0:
            lower_vec = [-np.inf, -thresh, thresh]
            upper_vec = [-thresh,  thresh, np.inf]
            p_mp_mat = torch.special.log_ndtr(-(self.w1 + self.beta) / xi)
            p_m_mat  = torch.special.log_ndtr( (self.w1 - self.beta) / xi)
            p_mm_mat = torch.special.log_ndtr(-(self.w1 - self.beta) / xi)
            for k in range(self.K):
                for t in range(self.T):
                    logc_vec = torch.zeros(3)
                    mu = self.beta[t, k].item()
                    temp -= (self.beta[t, k] * self.thresh_beta[t, k] * self.X[:, k, t]) / self.ns1
                    c_sum = torch.sum(
                        -0.5 * self.omega * ((temp + self.beta[t, k] * self.X[:, k, t] / self.ns1) ** 2)
                        + (self.y - 0.5) * (temp + self.beta[t, k] * self.X[:, k, t] / self.ns1)
                    )
                    p_mp = p_mp_mat[t, k]
                    p_m  = p_m_mat[t, k]
                    p_mm = p_mm_mat[t, k]
                    logc_vec[0] = c_sum + p_mp
                    logc_vec[1] = (torch.sum(-0.5 * self.omega * (temp ** 2) + (self.y - 0.5) * temp)
                                   + p_m + torch.log1p(-torch.exp(p_mp - p_m) + 1e-10))
                    logc_vec[2] = c_sum + p_mm
                    logc_vec -= logc_vec.max()
                    c_vec = torch.exp(logc_vec)
                    c_ind = torch.multinomial(c_vec / c_vec.sum(), num_samples=1).item()
                    lower, upper = lower_vec[c_ind], upper_vec[c_ind]
                    self.beta_hat[t, k] = torch.from_numpy(
                        np.asarray(r_truncnorm(1, mean=mu, sd=xi, a=lower, b=upper))
                    ).float()
                    self.thresh_beta[t, k] = self.RTGP_thresh(self.beta_hat[t, k], self.w1)
                    temp += (mu * self.thresh_beta[t, k] * self.X[:, k, t]) / self.ns1
        else:
            lower_vec = [-np.inf, thresh]
            upper_vec = [ thresh, np.inf]
            p_mp_mat = torch.special.log_ndtr(-(self.w1 + self.beta) / xi)
            p_mm_mat = torch.special.log_ndtr(-(self.w1 - self.beta) / xi)
            for k in range(self.K):
                for t in range(self.T):
                    mu = self.beta[t, k].item()
                    temp -= (mu * self.thresh_beta[t, k] * self.X[:, k, t]) / self.ns1
                    c_sum = torch.sum(
                        -0.5 * self.omega * ((temp + self.beta[t, k] * self.X[:, k, t] / self.ns1) ** 2)
                        + (self.y - 0.5) * (temp + self.beta[t, k] * self.X[:, k, t] / self.ns1)
                    )
                    logc_vec = torch.stack([c_sum + p_mp_mat[t, k], c_sum + p_mm_mat[t, k]])
                    logc_vec -= logc_vec.max()
                    c_vec = torch.exp(logc_vec)
                    c_ind = torch.multinomial(c_vec / c_vec.sum(), num_samples=1).item()
                    lower, upper = lower_vec[c_ind], upper_vec[c_ind]
                    self.beta_hat[t, k] = torch.from_numpy(
                        np.asarray(r_truncnorm(1, mean=mu, sd=xi, a=lower, b=upper))
                    ).float()
                    self.thresh_beta[t, k] = self.RTGP_thresh(self.beta_hat[t, k], self.w1)
                    temp += (self.beta[t, k] * self.thresh_beta[t, k] * self.X[:, k, t]) / self.ns1
        self.SR = self.update_SR()

    def update_eta(self):
        """Sample channel-interaction coefficients eta (conjugate Normal)."""
        temp = self.SR + self.S0 + self.beta0
        thresh_eta_X0 = self.thresh_eta[None, :] * self.X0 / self.ns2
        for v in range(self.V):
            temp -= self.eta[v] * thresh_eta_X0[:, v]
            sigma2_eta = 1 / (
                torch.sum((thresh_eta_X0[:, v] ** 2) * self.omega)
                + 1 / self.sigma2_eta + 1 / self.xisq
            )
            mu = sigma2_eta * (
                torch.sum((self.y - 0.5 - temp * self.omega) * thresh_eta_X0[:, v])
                + self.eta_hat[v] / self.xisq
            )
            self.eta[v] = torch.randn(1) * sigma2_eta.sqrt() + mu
            temp += self.eta[v] * thresh_eta_X0[:, v]
        self.S0 = self.update_S0()

    def update_eta_hat(self):
        """Sample eta_hat via mixture of truncated Normals (spike-and-slab)."""
        temp  = self.SR + self.S0 + self.beta0
        xi    = self.xisq.sqrt().item()
        thresh = self.w2.item()

        if self.w2 > 0:
            lower_vec = [-np.inf, -thresh, thresh]
            upper_vec = [-thresh,  thresh, np.inf]
            p_mp_mat = torch.special.log_ndtr(-(self.w2 + self.eta) / xi)
            p_m_mat  = torch.special.log_ndtr( (self.w2 - self.eta) / xi)
            p_mm_mat = torch.special.log_ndtr(-(self.w2 - self.eta) / xi)
            for v in range(self.V):
                mu = self.eta[v].item()
                temp -= mu * self.thresh_eta[v] * self.X0[:, v] / self.ns2
                c_sum = torch.sum(
                    -0.5 * self.omega * ((temp + self.eta[v] * self.X0[:, v] / self.ns2) ** 2)
                    + (self.y - 0.5) * (temp + self.eta[v] * self.X0[:, v] / self.ns2)
                )
                p_mp = p_mp_mat[v]; p_m = p_m_mat[v]; p_mm = p_mm_mat[v]
                logc_vec = torch.zeros(3)
                logc_vec[0] = c_sum + p_mp
                logc_vec[1] = (torch.sum(-0.5 * self.omega * (temp ** 2) + (self.y - 0.5) * temp)
                               + p_m + torch.log1p(-torch.exp(p_mp - p_m) + 1e-10))
                logc_vec[2] = c_sum + p_mm
                logc_vec -= logc_vec.max()
                c_vec = torch.exp(logc_vec)
                c_ind = torch.multinomial(c_vec / c_vec.sum(), num_samples=1).item()
                lower, upper = lower_vec[c_ind], upper_vec[c_ind]
                self.eta_hat[v] = torch.from_numpy(
                    np.asarray(r_truncnorm(1, mean=mu, sd=xi, a=lower, b=upper))
                ).float()
                self.thresh_eta[v] = self.RTGP_thresh(self.eta_hat[v], self.w2)
                temp += mu * self.thresh_eta[v] * self.X0[:, v] / self.ns2
        else:
            lower_vec = [-torch.inf, thresh]
            upper_vec = [ thresh,    torch.inf]
            p_mp_mat = torch.special.log_ndtr(-(self.w2 + self.eta) / xi)
            p_mm_mat = torch.special.log_ndtr(-(self.w2 - self.eta) / xi)
            for v in range(self.V):
                mu = self.eta[v].item()
                temp -= mu * self.thresh_eta[v] * self.X0[:, v] / self.ns2
                c_sum = torch.sum(
                    -0.5 * self.omega * ((temp + self.eta[v] * self.X0[:, v] / self.ns2) ** 2)
                    + (self.y - 0.5) * (temp + self.eta[v] * self.X0[:, v] / self.ns2)
                )
                logc_vec = torch.stack([c_sum + p_mp_mat[v], c_sum + p_mm_mat[v]])
                logc_vec -= logc_vec.max()
                c_vec = torch.exp(logc_vec)
                c_ind = torch.multinomial(c_vec / c_vec.sum(), num_samples=1).item()
                lower, upper = lower_vec[c_ind], upper_vec[c_ind]
                self.eta_hat[v] = torch.from_numpy(
                    np.asarray(r_truncnorm(1, mean=mu, sd=xi, a=lower, b=upper))
                ).float()
                self.thresh_eta[v] = self.RTGP_thresh(self.eta_hat[v], self.w2)
                temp += mu * self.thresh_eta[v] * self.X0[:, v] / self.ns2
        self.thresh_eta = self.RTGP_thresh(self.eta_hat, self.w2)
        self.S0 = self.update_S0()

    def update_w1(self):
        """Sample threshold w1 from a discrete grid via posterior log-probabilities."""
        w_lower = torch.quantile(torch.abs(self.beta_hat), 0.25)
        w_upper = torch.quantile(torch.abs(self.beta_hat), 0.90)
        w_cand  = torch.linspace(w_lower, w_upper, self.M)
        for ind in range(self.M):
            thresh_temp = self.RTGP_thresh(self.beta_hat, w_cand[ind])
            SR_temp = torch.einsum('tk,nkt->n', self.beta * thresh_temp, self.X) / self.ns1
            eta = self.S0 + SR_temp + self.beta0
            self.w_log_post[ind] = torch.sum(self.y * eta - log1pexp(eta)) + self.w_log_prior[ind]
        logp_max = self.w_log_post.max()
        prob = torch.exp(self.w_log_post - logp_max)
        self.w1 = w_cand[torch.multinomial(prob / prob.sum(), num_samples=1).item()]
        self.thresh_beta = self.RTGP_thresh(self.beta_hat, self.w1)
        self.SR = self.update_SR()

    def update_w2(self):
        """Sample threshold w2 from a discrete grid via posterior log-probabilities."""
        w_lower = torch.quantile(torch.abs(self.eta_hat), 0.25)
        w_upper = torch.quantile(torch.abs(self.eta_hat), 0.90)
        w_cand  = torch.linspace(w_lower, w_upper, self.M)
        for ind in range(self.M):
            thresh_temp = self.RTGP_thresh(self.eta_hat, w_cand[ind])
            S0_temp = self.X0 @ (self.eta * thresh_temp) / self.ns2
            eta = self.SR + S0_temp
            self.w_log_post[ind] = torch.sum(self.y * eta - log1pexp(eta)) + self.w_log_prior[ind]
        logp_max = self.w_log_post.max()
        prob = torch.exp(self.w_log_post - logp_max)
        self.w2 = w_cand[torch.multinomial(prob / prob.sum(), num_samples=1).item()]
        self.thresh_eta = self.RTGP_thresh(self.eta_hat, self.w2)
        self.S0 = self.update_S0()

    def update_beta0(self):
        """Sample intercept beta0 (conjugate Normal)."""
        temp = self.SR + self.S0
        sigma2 = 1 / (torch.sum(self.omega) + 1 / self.sigma2_beta0)
        mu = sigma2 * torch.sum(self.y - 0.5 - temp * self.omega)
        self.beta0 = torch.randn(1) * sigma2.sqrt() + mu

    def update_sigma2_beta0(self):
        """Sample variance of beta0 prior (inverse-Gamma)."""
        a = 0.5 + 0.0001
        b = self.beta0 ** 2 / 2 + 0.0001
        self.sigma2_beta0 = 1 / torch.distributions.Gamma(a, b).sample()

    def update_sigma2_eta(self):
        """Sample variance of eta prior (inverse-Gamma)."""
        a = self.V / 2 + self.a_sig_eta
        b = torch.sum(self.eta ** 2) / 2 + self.b_sig_eta
        self.sigma2_eta = 1 / torch.distributions.Gamma(a, b).sample()

    def update_sigma2_e(self):
        """Sample variance of GP coefficient e (inverse-Gamma)."""
        a = (self.K * self.L) / 2 + 0.0001
        b = torch.sum(self.e ** 2 / self.lamb[:, None]) / 2 + 0.0001
        self.sigma2_e = 1 / torch.distributions.Gamma(a, b).sample()

    def update_loglik_y(self):
        """Compute log p(y | current parameters) = sum_i [y_i*mu_i - log(1+exp(mu_i))]."""
        mu = self.SR + self.S0 + self.beta0
        return torch.sum(self.y * mu - log1pexp(mu))

    # ------------------------------------------------------------------
    # MCMC storage
    # ------------------------------------------------------------------

    def make_mcmc_samples(self):
        """Allocate zero-filled tensors to hold all MCMC samples."""
        self.mcmc_e           = torch.zeros((self.mcmc_sample, self.L, self.K))
        self.mcmc_beta        = torch.zeros((self.mcmc_sample, self.T, self.K))
        self.mcmc_beta_hat    = torch.zeros((self.mcmc_sample, self.T, self.K))
        self.mcmc_thresh_beta = torch.zeros((self.mcmc_sample, self.T, self.K))
        self.mcmc_w1          = torch.zeros(self.mcmc_sample)
        self.mcmc_eta         = torch.zeros((self.mcmc_sample, self.V))
        self.mcmc_eta_hat     = torch.zeros((self.mcmc_sample, self.V))
        self.mcmc_thresh_eta  = torch.zeros((self.mcmc_sample, self.V))
        self.mcmc_w2          = torch.zeros(self.mcmc_sample)
        self.mcmc_sigma2_eta  = torch.zeros(self.mcmc_sample)
        self.mcmc_sigma2_e    = torch.zeros(self.mcmc_sample)
        self.mcmc_xisq        = torch.zeros(self.mcmc_sample)
        self.mcmc_beta0       = torch.zeros(self.mcmc_sample)

    def save_mcmc_samples(self, mcmc_iter):
        """Write current parameter values into the mcmc_* arrays at mcmc_iter."""
        self.mcmc_e[mcmc_iter]           = self.e
        self.mcmc_beta[mcmc_iter]        = self.beta
        self.mcmc_beta_hat[mcmc_iter]    = self.beta_hat
        self.mcmc_thresh_beta[mcmc_iter] = self.thresh_beta
        self.mcmc_w1[mcmc_iter]          = self.w1
        self.mcmc_eta[mcmc_iter]         = self.eta
        self.mcmc_eta_hat[mcmc_iter]     = self.eta_hat
        self.mcmc_thresh_eta[mcmc_iter]  = self.thresh_eta
        self.mcmc_w2[mcmc_iter]          = self.w2
        self.mcmc_sigma2_eta[mcmc_iter]  = self.sigma2_eta
        self.mcmc_sigma2_e[mcmc_iter]    = self.sigma2_e
        self.mcmc_xisq[mcmc_iter]        = self.xisq
        self.mcmc_beta0[mcmc_iter]       = self.beta0

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def _save_checkpoint(self, path, completed_iter):
        """Save full MCMC state to disk so the chain can be resumed cleanly.

        Saves R's .Random.seed so that pgdraw / rtruncnorm random streams
        continue from exactly where they left off after a resume.
        """
        import pickle
        r_seed = list(ro.r('.Random.seed'))   # capture R's current RNG state
        ckpt = {
            'completed_iter': completed_iter,
            'state': {
                'e':          self.e.clone(),
                'beta':       self.beta.clone(),
                'beta_hat':   self.beta_hat.clone(),
                'eta':        self.eta.clone(),
                'eta_hat':    self.eta_hat.clone(),
                'w1':         self.w1.clone() if torch.is_tensor(self.w1) else torch.tensor(self.w1),
                'w2':         self.w2.clone() if torch.is_tensor(self.w2) else torch.tensor(self.w2),
                'sigma2_eta': self.sigma2_eta.clone(),
                'beta0':      self.beta0.clone(),
                'xisq':       self.xisq.clone() if torch.is_tensor(self.xisq) else torch.tensor(self.xisq),
                'omega':      self.omega.clone(),
                'sigma2_e':   (self.sigma2_e.clone() if torch.is_tensor(self.sigma2_e)
                               else torch.tensor(self.sigma2_e)),
            },
            'mcmc': {
                'mcmc_e':           self.mcmc_e.clone(),
                'mcmc_beta':        self.mcmc_beta.clone(),
                'mcmc_beta_hat':    self.mcmc_beta_hat.clone(),
                'mcmc_thresh_beta': self.mcmc_thresh_beta.clone(),
                'mcmc_w1':          self.mcmc_w1.clone(),
                'mcmc_eta':         self.mcmc_eta.clone(),
                'mcmc_eta_hat':     self.mcmc_eta_hat.clone(),
                'mcmc_thresh_eta':  self.mcmc_thresh_eta.clone(),
                'mcmc_w2':          self.mcmc_w2.clone(),
                'mcmc_sigma2_eta':  self.mcmc_sigma2_eta.clone(),
                'mcmc_sigma2_e':    self.mcmc_sigma2_e.clone(),
                'mcmc_xisq':        self.mcmc_xisq.clone(),
                'mcmc_beta0':       self.mcmc_beta0.clone(),
            },
            'loglik_y':      self.loglik_y.clone(),
            'total_iter':    self.total_iter,
            'mcmc_burnin':   self.mcmc_burnin,
            'r_random_seed': r_seed,   # R RNG state for clean resume
        }
        with open(path, 'wb') as f:
            pickle.dump(ckpt, f)
        print(f'\n[checkpoint] saved at iter {completed_iter} -> {path}')

    # ------------------------------------------------------------------
    # Main MCMC loops
    # ------------------------------------------------------------------

    def fit_si(self, mute=False, start_iter=0, checkpoint_every=0, checkpoint_path=None):
        """Run SIRTGP Gibbs sampler (signal + interaction terms).

        Parameters
        ----------
        start_iter       : resume from this iteration (0 = fresh start)
        checkpoint_every : save checkpoint every N iterations (0 = disabled)
        checkpoint_path  : file path for checkpoint pickle
        """
        for i in tqdm(range(start_iter, self.total_iter), disable=mute):
            if self.first_burnin <= i < self.mcmc_burnin:
                self.xisq = self.xisq_vec[i - self.first_burnin]
            self.update_omega()
            self.update_e()
            self.update_beta_hat()
            self.update_eta()
            self.update_eta_hat()
            self.update_sigma2_e()
            self.update_w1()
            self.update_w2()
            self.update_sigma2_eta()
            self.update_beta0()
            self.update_sigma2_beta0()
            self.loglik_y[i] = self.update_loglik_y()
            if i >= self.mcmc_burnin and (i - self.mcmc_burnin) % self.mcmc_thinning == 0:
                self.save_mcmc_samples((i - self.mcmc_burnin) // self.mcmc_thinning)
            if checkpoint_every > 0 and checkpoint_path is not None:
                if (i + 1) % checkpoint_every == 0:
                    self._save_checkpoint(checkpoint_path, i + 1)

    def fit_s(self, mute=False, start_iter=0, checkpoint_every=0, checkpoint_path=None):
        """Run RTGP Gibbs sampler (signal term only; w2 fixed at 0).

        Parameters
        ----------
        start_iter       : resume from this iteration (0 = fresh start)
        checkpoint_every : save checkpoint every N iterations (0 = disabled)
        checkpoint_path  : file path for checkpoint pickle
        """
        # Fix interaction parameters to zero for the entire run.
        self.w2        = 0
        self.eta       = torch.zeros(self.V)
        self.thresh_eta = torch.zeros(self.V)
        self.S0        = self.update_S0()
        for i in tqdm(range(start_iter, self.total_iter), disable=mute):
            self.update_omega()
            self.update_e()
            self.update_beta_hat()
            self.update_beta0()
            self.update_sigma2_beta0()
            self.update_w1()
            self.loglik_y[i] = self.update_loglik_y()
            if i >= self.mcmc_burnin and (i - self.mcmc_burnin) % self.mcmc_thinning == 0:
                self.save_mcmc_samples((i - self.mcmc_burnin) // self.mcmc_thinning)
            if checkpoint_every > 0 and checkpoint_path is not None:
                if (i + 1) % checkpoint_every == 0:
                    self._save_checkpoint(checkpoint_path, i + 1)

    # ------------------------------------------------------------------
    # Posterior summaries and prediction
    # ------------------------------------------------------------------

    def post_means(self):
        """Return posterior means of all MCMC-tracked quantities."""
        return (
            self.mcmc_beta.mean(0),
            self.mcmc_eta.mean(0),
            self.mcmc_beta_hat.mean(0),
            self.mcmc_eta_hat.mean(0),
            self.mcmc_thresh_beta.mean(0),
            self.mcmc_thresh_eta.mean(0),
            self.mcmc_w1.mean(),
            self.mcmc_w2.mean(),
            self.mcmc_sigma2_eta.mean(),
            self.mcmc_sigma2_e.mean(),
            self.mcmc_xisq.mean(),
            self.mcmc_beta0.mean(),
        )

    def predict_score(self, X_test, X0_test):
        """Posterior predictive probability for each test trial.

        Uses logit link: p_i = sigmoid(mu_i), then averages Bernoulli draws
        across all stored MCMC samples.

        Returns
        -------
        prob : (N_test,) tensor of posterior mean probabilities
        """
        test_n = X_test.shape[0]
        pred_U = torch.zeros(self.mcmc_sample, test_n)
        for i in range(self.mcmc_sample):
            mu = torch.einsum(
                'tk,nkt->n',
                self.mcmc_beta[i] * self.mcmc_thresh_beta[i], X_test
            ) / self.ns1
            mu += X0_test @ (self.mcmc_eta[i] * self.mcmc_thresh_eta[i]) / self.ns2
            mu += self.mcmc_beta0[i]
            p = torch.sigmoid(mu)
            pred_U[i] = torch.bernoulli(p)
        return pred_U.mean(0)
