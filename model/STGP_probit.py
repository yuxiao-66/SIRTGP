import torch
from tqdm import tqdm
from scipy.stats import truncnorm
import numpy as np

import rpy2
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
import rpy2.robjects.numpy2ri

pnorm_f = rpy2.robjects.r['pnorm']
#ro.numpy2ri.activate()
from rpy2.robjects import numpy2ri, default_converter, conversion

numpy_converter = conversion.Converter('numpy converter')
numpy_converter += numpy2ri.converter

conversion.set_conversion(numpy_converter + default_converter)

GPfit = importr('BayesGPfit')

class STGP_probit():
    def __init__(self, Y, X, X0,
                poly_degree=10, a=0.1, b=1,
                init_e = None, 
                init_eta = None,
                init_beta0 = None,
                init_nu1 = None,
                init_nu2 = None,
                init_sigma2_eta = None,
                init_z = None,
                lr=0.01,
                tausq = 0.0001,
                grid_step=10, 
                first_burnin=100, second_burnin = 100, 
                thin=1, mcmc_sample=100,
                step_adjust_accept = 100,
                maxiter_adjust_accept = 5000,
                target_accept = 0.60):
        
        self.y = Y # binary out come, N
        self.X = X # EEG data, T by K by N
        self.X0 = X0 # EEG data, T by K by N
        self.N = X.shape[2] # num of images
        self.K = X.shape[1] # num of channels
        self.T = X.shape[0] # num of timepoints


        d=1
        grids = GPfit.GP_generate_grids(d = d, num_grids = self.T, grids_lim = np.array((-1,1)))
        lamb = GPfit.GP_eigen_value(poly_degree=poly_degree, a=a, b=b, d=d)
        Xmat = GPfit.GP_eigen_funcs_fast(grids = grids, poly_degree=poly_degree, a=a, b=b)
        #self.B = torch.from_numpy(Xmat).float()
        self.B = torch.from_numpy(np.array(Xmat)).float()

        #self.lamb = torch.from_numpy(lamb).float()
        lamb = np.array(lamb)
        self.lamb = torch.from_numpy(lamb).float()

        self.L = self.B.shape[1]

        self.ns1 = self.T * self.K
        self.ns2 = int(self.K * (self.K - 1) / 2)
        self.V = int(self.K * (self.K - 1) / 2)
        # self.ns2=1
        # self.ns1=1

        if self.X0.shape[0] != self.V:
            self.X0 = self.X0.t()


        self.one_num = self.y.sum().int()
        self.zero_num = (self.N - self.one_num).int()
        self.y_one = (self.y == 1).nonzero().view(-1)
        self.y_zero = (self.y == 0).nonzero().view(-1)  

        self.lr = lr #learning reate
        self.lr2 = lr ** 2
        self.a=0.001
        self.b=0.001
        self.tausq = tausq

        self.M = grid_step
        self.nu_log_prior_p = torch.log(torch.ones(self.M) / self.M)
        self.nu_log_post_p = torch.zeros(self.M)

        ### mcmc settings
        self.first_burnin = first_burnin
        self.second_burnin = second_burnin
        self.mcmc_burnin = first_burnin + second_burnin 
        self.mcmc_thinning = thin
        self.mcmc_sample = mcmc_sample 
        self.total_iter = self.mcmc_burnin + self.mcmc_sample * self.mcmc_thinning

        self.step_adjust_accept = step_adjust_accept
        self.maxiter_adjust_accept = maxiter_adjust_accept
        self.target_accept = target_accept
        self.accept_count = 0
        self.accept_rate = 0.0

        #initialization
        
        if init_e is None:
            init_e = torch.randn(self.L, self.K, dtype=torch.float)*1

        if init_z is None:
           init_z = torch.randn(self.N, dtype=torch.float)

        if init_eta is None:
            init_eta = torch.randn(self.V, dtype=torch.float)
            #init_eta = torch.zeros(self.V, dtype=torch.float)

        if init_nu1 is None:
            init_nu1 = torch.zeros(1, dtype=torch.float)

        if init_nu2 is None:
            init_nu2 = torch.zeros(1, dtype=torch.float)
        
        if init_sigma2_eta is None:
            init_sigma2_eta = torch.ones(1, dtype=torch.float)

        if init_z is None:
            init_z = torch.ones(1, dtype=torch.float)
        
        if init_beta0 is None:
            init_beta0 = torch.zeros(1)

        self.z = init_z
        self.e = init_e.requires_grad_()
        self.eta = init_eta.requires_grad_()
        self.nu1 = init_nu1
        self.nu2 = init_nu2
        self.sigma2_eta = init_sigma2_eta
        self.sigma2_e = 10000
        self.beta0 =init_beta0
        self.sigma2_beta0 = torch.ones(1)
             
        self.beta = self.B @ self.e.detach()
        self.thresh_beta = self.STGP_thresh(self.beta, self.nu1)
        self.thresh_eta = self.STGP_thresh(self.eta.detach(), self.nu2)


        self.loglik_y = torch.zeros(self.total_iter)
        self.accept_rate_vec = torch.zeros(self.total_iter)

        self.make_mcmc_samples()
           

    def STGP_thresh(self, x, nu):
        thresh = torch.sign(x) * (torch.abs(x) - nu) * (torch.abs(x) > nu)
        #thresh = torch.arctan( torch.sign(beta) * (torch.abs(beta) - nu) /0.1)
        return thresh
    
    def sistgp_fit(self):
        for i in tqdm(range(self.total_iter)):
            self.update_z()
            self.update_beta0()
            self.update_sigma2_beta0()
            self.update_e()
            self.update_eta()
            #if ((i >= self.first_burnin//2)):
            self.update_nu1()
            self.update_nu2()
            self.update_sigma2_eta()
            self.update_loglik_y(i)
            self.update_accept_rate(i)
            self.update_step_size(i)
            
            if i >= self.mcmc_burnin:
                    if (i - self.mcmc_burnin) % self.mcmc_thinning == 0:
                        mcmc_iter = int((i - self.mcmc_burnin) / self.mcmc_thinning)
                        self.save_mcmc_samples(mcmc_iter)

    def sstgp_fit(self):
        self.nu2=0
        self.eta = torch.zeros(self.V, dtype=torch.float)
        self.thresh_eta = torch.zeros(self.V, dtype=torch.float)
        for i in range(self.total_iter):
            self.update_z()
            self.update_e()
            self.update_beta0()
            self.update_sigma2_beta0()
            if ((i >= self.first_burnin)):
                self.update_nu1()
            self.update_loglik_y(i)
            self.update_accept_rate(i)
            self.update_step_size(i)
            if i >= self.mcmc_burnin:
                    if (i - self.mcmc_burnin) % self.mcmc_thinning == 0:
                        mcmc_iter = int((i - self.mcmc_burnin) / self.mcmc_thinning)
                        self.save_mcmc_samples(mcmc_iter)


    def update_z(self):
        with torch.no_grad():
            z_temp = torch.sum( self.thresh_beta[:,:, None] * self.X ,(0,1)) / self.ns1 + self.thresh_eta @ self.X0 / self.ns2 + self.beta0
            self.z[self.y_one] = torch.from_numpy(truncnorm.rvs(0, float('inf'), loc=z_temp[self.y_one], scale=1, size=self.one_num)).float()
            self.z[self.y_zero] = torch.from_numpy(truncnorm.rvs(float('-inf'), 0, loc=z_temp[self.y_zero] , scale=1, size=self.zero_num)).float()

    def prior(self, x, sigma2):
        return torch.sum(-0.5 * (x ** 2)/(sigma2))
    

    def log_ll(self, e, eta, nu1, nu2):
        thresh_beta = self.STGP_thresh(self.B @ e, nu1)
        thresh_eta = self.STGP_thresh(eta, nu2)
        mu = torch.sum(thresh_beta[:,:, None] * self.X ,(0,1)) / self.ns1 + thresh_eta @ self.X0 / self.ns2 + self.beta0
        logll = -0.5 * torch.sum((self.z - mu) ** 2) / self.tausq
        return logll
    
    def y_log_ll(self, e, eta, nu1, nu2):
        thresh_beta = self.STGP_thresh(self.B @ e, nu1)
        thresh_eta = self.STGP_thresh(eta, nu2) 
        mu = torch.sum(thresh_beta[:,:, None] * self.X ,(0,1)) / self.ns1 + thresh_eta @ self.X0 / self.ns2 + self.beta0
        #log_cdf = torch.distributions.Normal(0,1).cdf(mu).log()
        #log_1cdf = torch.log1p(-torch.distributions.Normal(0,1).cdf(mu))
        log_cdf = torch.from_numpy(pnorm_f(mu.numpy(), log_p=True))
        log_1cdf = torch.from_numpy(pnorm_f(mu.numpy(), log_p=True, lower_tail=False))
        logll = torch.sum(self.y * log_cdf + (1-self.y) * log_1cdf)
        return logll
    
    def proposal_den(self, x, x_new, lr2, d_log):
        return(-0.5 * torch.sum((x - x_new - 0.5 * lr2 * d_log)**2)/ lr2)   
    

    def update_e(self):
        dim = self.e.size()
        Z = torch.randn(dim)
        U = torch.rand(1)

        log_den_curr = self.prior(self.e, self.lamb[:,None] * self.sigma2_e) + self.log_ll(self.e, self.eta.detach(), self.nu1, self.nu2)
        grad_log_den_curr = torch.autograd.grad(log_den_curr,self.e)[0]
        
        ## proposal
        self.e_new = self.e + self.lr2 * grad_log_den_curr.detach() / 2 + self.lr * Z   
        log_den_new = self.prior(self.e_new, self.lamb[:,None] * self.sigma2_e) + self.log_ll(self.e_new, self.eta.detach(), self.nu1, self.nu2)
        grad_log_den_new = torch.autograd.grad(log_den_new, self.e_new)[0]

        with torch.no_grad():
            log_prop_curr = self.proposal_den(self.e, self.e_new, self.lr2, grad_log_den_new)
            log_prop_new = self.proposal_den(self.e_new, self.e, self.lr2, grad_log_den_curr)

            ldiff = log_den_new - log_den_curr - log_prop_new + log_prop_curr

        if(ldiff >= torch.log(U)):
            self.e = self.e_new
            self.beta = self.B @ self.e.detach()
            self.thresh_beta = self.STGP_thresh(self.beta, self.nu1)
            self.accept_count += 1


    def update_eta(self):
        dim = self.eta.size()
        Z = torch.randn(dim)
        U = torch.rand(1)

        log_den_curr = self.prior(self.eta, self.sigma2_eta) + self.log_ll(self.e.detach(), self.eta, self.nu1, self.nu2)
        grad_log_den_curr = torch.autograd.grad(log_den_curr,self.eta)[0]
        
        ## proposal
        self.eta_new = self.eta + self.lr2 * grad_log_den_curr.detach() / 2 + self.lr * Z   
        log_den_new = self.prior(self.eta_new, self.sigma2_eta) + self.log_ll(self.e.detach(), self.eta_new, self.nu1, self.nu2)
        grad_log_den_new = torch.autograd.grad(log_den_new, self.eta_new)[0]

        with torch.no_grad():
            log_prop_curr = self.proposal_den(self.eta, self.eta_new, self.lr2, grad_log_den_new)
            log_prop_new = self.proposal_den(self.eta_new, self.eta, self.lr2, grad_log_den_curr)

            ldiff = log_den_new - log_den_curr - log_prop_new + log_prop_curr

        if(ldiff >= torch.log(U)):
            self.eta = self.eta_new
            self.thresh_eta = self.STGP_thresh(self.eta, self.nu2)
            #self.accept_count += 1

    def update_nu1(self):
        with torch.no_grad():
            self.nu_log_post_p = torch.zeros(self.M)
            nu_grids = torch.linspace(self.beta.abs().quantile(0.25), self.beta.abs().quantile(0.9), steps=self.M)
            for m in range(self.M):
                ll_temp = self.log_ll(self.e, self.eta, nu_grids[m], self.nu2)
                self.nu_log_post_p[m] = ll_temp + self.nu_log_prior_p[m]
                
            max_log_prob = torch.max(self.nu_log_post_p)
            samp_prob = torch.exp(self.nu_log_post_p - max_log_prob)
            samp_prob = samp_prob/torch.sum(samp_prob)
            
            self.nu_post_prob = samp_prob.detach()
            dist=torch.distributions.categorical.Categorical(probs=samp_prob)
            self.nu1 = nu_grids[dist.sample()]
            self.thresh_beta = self.STGP_thresh(self.beta, self.nu1)

    def update_nu2(self):
        with torch.no_grad():
            self.nu_log_post_p = torch.zeros(self.M)
            nu_grids = torch.linspace(self.eta.abs().quantile(0.25), self.eta.abs().quantile(0.9), steps=self.M)
            for m in range(self.M):
                ll_temp = self.log_ll(self.e, self.eta, self.nu1, nu_grids[m])
                self.nu_log_post_p[m] = ll_temp + self.nu_log_prior_p[m]
                
            max_log_prob = torch.max(self.nu_log_post_p)
            samp_prob = torch.exp(self.nu_log_post_p - max_log_prob)
            samp_prob = samp_prob/torch.sum(samp_prob)
            
            self.nu_post_prob = samp_prob.detach()
            dist=torch.distributions.categorical.Categorical(probs=samp_prob)
            self.nu2 = nu_grids[dist.sample()]
            self.thresh_eta = self.STGP_thresh(self.eta, self.nu2)

    def update_sigma2_eta(self):
        a_eps_new = self.V / 2 + self.a
        b_eps_new = torch.sum(self.eta ** 2) / 2 + self.b
        m = torch.distributions.Gamma(a_eps_new, b_eps_new)
        self.sigma2_eta = 1 / m.sample()
    
    def update_beta0(self):

        temp = self.z - torch.sum(self.thresh_beta[:,:, None] * self.X ,(0,1)) / self.ns1 - self.thresh_eta @ self.X0 / self.ns2 - self.beta0
        sigma2_beta0 = 1 / (self.N + 1/self.sigma2_beta0)
        mu_beta = sigma2_beta0 * (torch.sum(temp))
        m = torch.distributions.Normal(mu_beta, torch.sqrt(sigma2_beta0))
        self.beta0 = m.sample()

    def update_sigma2_beta0(self):
        a_eps_new = 1 / 2 + 0.0001
        b_eps_new = torch.sum(self.beta0 ** 2) / 2 + 0.0001
        m = torch.distributions.Gamma(a_eps_new, b_eps_new)
        self.sigma2_eta = 1 / m.sample()


    def adjust_acceptance(self, accept, sgm, target):
        y = 1.0 + 1000.0 * (accept - target)**3
        if y < 0.9:
            y = 0.9
        if y > 1.1:
            y = 1.1
        sgm *= y
        return sgm

    def update_accept_rate(self, i):
        if i % self.step_adjust_accept == 0:
            self.accept_rate = self.accept_count / self.step_adjust_accept
            self.accept_count = 0
            
    def update_step_size(self, i):
        if i < self.maxiter_adjust_accept:
            if i % self.step_adjust_accept == 0:
                self.lr = self.adjust_acceptance(self.accept_rate, self.lr, self.target_accept)
                self.lr2 = self.lr ** 2

    def update_loglik_y(self,i):
       with torch.no_grad():
            self.loglik_y[i] = self.log_ll(self.e, self.eta, self.nu1, self.nu2)
            self.accept_rate_vec[i] = self.accept_rate

    def make_mcmc_samples(self):
        self.mcmc_e = torch.zeros(self.mcmc_sample, self.L, self.K)
        self.mcmc_beta = torch.zeros(self.mcmc_sample, self.T, self.K)
        self.mcmc_thresh_beta = torch.zeros(self.mcmc_sample, self.T, self.K)
        self.mcmc_nu1 = torch.zeros(self.mcmc_sample)

        self.mcmc_eta = torch.zeros(self.mcmc_sample, self.V)
        self.mcmc_thresh_eta = torch.zeros(self.mcmc_sample, self.V)
        self.mcmc_nu2 = torch.zeros(self.mcmc_sample)

        self.mcmc_sigma2_eta = torch.zeros(self.mcmc_sample)
        self.mcmc_beta0 = torch.zeros(self.mcmc_sample)
       


    def save_mcmc_samples(self, mcmc_iter):
        self.mcmc_e[mcmc_iter,:,:] = self.e.detach()
        self.mcmc_beta[mcmc_iter,:,:] = self.beta.detach()
        self.mcmc_thresh_beta[mcmc_iter,:,:] = self.thresh_beta.detach()
        self.mcmc_nu1[mcmc_iter] = self.nu1

        self.mcmc_eta[mcmc_iter,:] = self.eta.detach()
        self.mcmc_thresh_eta[mcmc_iter,:] = self.thresh_eta.detach()
        self.mcmc_nu2[mcmc_iter] = self.nu2

        self.mcmc_sigma2_eta[mcmc_iter] = self.sigma2_eta
        self.mcmc_beta0[mcmc_iter] = self.beta0
    
    def post_means(self):
        post_beta = torch.mean(self.mcmc_beta, 0)
        post_eta = torch.mean(self.mcmc_eta, 0)

        post_thresh_beta = torch.mean(self.mcmc_thresh_beta, 0)
        post_thresh_eta = torch.mean(self.mcmc_thresh_eta, 0)

        post_nu1 = torch.mean(self.mcmc_nu1)
        post_nu2 = torch.mean(self.mcmc_nu2)

        return post_beta, post_eta, post_thresh_beta, post_thresh_eta, post_nu1, post_nu2
       


    def predict_score(self, X_test, X0_test):
        ndraw = self.mcmc_sample
        test_n = X_test.shape[2]

        pred_U = torch.zeros(ndraw, test_n)
        for i in range(ndraw):
            mu =torch.sum(self.mcmc_thresh_beta[i,:,:, None] * X_test ,(0,1)) / self.ns1 + self.mcmc_thresh_eta[i] @ X0_test / self.ns2 +  self.mcmc_beta0[i]
            z = torch.randn(test_n)+mu
            #pred_U[i] = (z > 0)*1
            p = torch.special.ndtr(z)
            pred_U[i] = torch.bernoulli(p)
            # p = pnorm_f(mu.numpy(), log_p=False)
            # pred_U[i] = torch.from_numpy(np.random.binomial(1, p))
        prob = torch.mean(pred_U,0)
        return prob

