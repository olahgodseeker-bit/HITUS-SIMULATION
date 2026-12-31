""" 
Hinge-Inclusion: Likelihood-based Parameter Recovery - beta fit with bounded L-BFGS-B + weak hierarchical (empirical Bayes) Gaussian prior 
- h and tau fit as plain bounded parameters under L-BFGS-B - alpha uses hard np.clip(0.01, 0.99) 
- H panel: plain scatter (no error bars) 
- n_couplings=4, n_boot=20, n_agents=60, inline plotting """ 
import numpy as np 
from scipy.optimize import minimize 
from scipy.stats import pearsonr 
import matplotlib 
matplotlib.use("inline") # Colab inline backend 
import matplotlib.pyplot as plt 
# ------------------------------------------------------------ # 1. GENERATIVE MODEL 
# ------------------------------------------------------------ 
def simulate_agent(alpha0, beta, h_true, tau, n_trials=200,  n_couplings=4, condition='baseline', seed=None): 
 rng = np.random.default_rng(seed) 
 couplings = np.linspace(np.pi / 2, np.pi, n_couplings)  block_size = n_trials // n_couplings 
 C_hat = np.zeros(4) 
 alpha = alpha0 
 actions, outcomes, delta_Cs, errors, alphas = [], [], [], [], [] 
 for t in range(n_trials): 
 block = min(t // block_size, n_couplings - 1)  rot = couplings[block]
 logits = tau * C_hat 
 probs = np.exp(logits - logits.max()) 
 probs /= probs.sum() 
 a = rng.choice(4, p=probs) 
 true_out = np.cos(rot) * a + np.sin(rot) * (a % 2)  s = true_out + rng.normal(0, 0.05) 
 delta = s - C_hat[a] 
 C_hat[a] += alpha * delta 
 if t > 0 and t % block_size == 0: 
 delta_C = abs(couplings[block] - couplings[block - 1]) 
 else: 
 delta_C = 0.0 
 if condition == 'baseline': 
 alpha_target = h_true * delta_C + (1 - h_true) * abs(delta) 
 elif condition == 'noise': 
 alpha_target = h_true * delta_C + (1 - h_true) * abs(delta) + rng.normal(0, 0.05) 
 elif condition == 'third_reg': 
 third = abs(true_out - np.mean(outcomes[-10:])) if len(outcomes) > 10 else 0.0 
 alpha_target = h_true * delta_C + (1 - h_true) * 0.5 * abs(delta) + (1 - h_true) * 0.5 * third 
 elif condition == 'nonlinear': 
 alpha_target = h_true * (1 / (1 + np.exp(-5 * (delta_C - 0.3)))) + (1 - h_true) * abs(delta) 
 else: 
 raise ValueError(f"unknown condition: {condition}") 
 alpha = np.clip(alpha + beta * (alpha_target - alpha), 0.01, 0.99) 
 actions.append(a) 
 outcomes.append(s) 
 delta_Cs.append(delta_C) 
 errors.append(abs(delta)) 
 alphas.append(alpha)
 return dict(actions=np.array(actions), outcomes=np.array(outcomes), 
 delta_C=np.array(delta_Cs), errors=np.array(errors), 
 alpha=np.array(alphas), beta_true=beta, h_true=h_true, 
 tau_true=tau) 
# ------------------------------------------------------------ # 2. CONDITION-AWARE LIKELIHOOD + WEAK PRIOR ON BETA # ------------------------------------------------------------ 
def neg_log_likelihood(params, actions, outcomes, alpha0=0.3,  n_couplings=4, condition='baseline',  mu_beta=0.15, sigma_beta=0.2):  beta, h, tau = params 
 if not (0.001 <= beta <= 0.6 and 0 <= h <= 1 and 0.1 <= tau <= 20): 
 return 1e12 
 n_trials = len(actions) 
 block_size = n_trials // n_couplings 
 couplings = np.linspace(np.pi / 2, np.pi, n_couplings) 
 C_hat = np.zeros(4) 
 alpha = alpha0 
 nll = 0.0 
 for t, (a, s) in enumerate(zip(actions, outcomes)):  block = min(t // block_size, n_couplings - 1)  rot = couplings[block] 
 logits = tau * C_hat 
 probs = np.exp(logits - logits.max()) 
 probs /= probs.sum() 
 nll -= np.log(probs[a] + 1e-12) 
 delta = s - C_hat[a] 
 C_hat[a] += alpha * delta 
 if t > 0 and t % block_size == 0:
 delta_C = abs(couplings[block] - couplings[block - 1]) 
 else: 
 delta_C = 0.0 
 if condition == 'baseline': 
 alpha_target = h * delta_C + (1 - h) * abs(delta)  elif condition == 'noise': 
 alpha_target = h * delta_C + (1 - h) * abs(delta)  elif condition == 'third_reg': 
 true_out = np.cos(rot) * a + np.sin(rot) * (a % 2)  third = abs(true_out - np.mean(outcomes[max(0, t - 10):t])) if t > 10 else 0.0 
 alpha_target = h * delta_C + (1 - h) * 0.5 * abs(delta) + (1 - h) * 0.5 * third 
 elif condition == 'nonlinear': 
 alpha_target = h * (1 / (1 + np.exp(-5 * (delta_C - 0.3)))) + (1 - h) * abs(delta) 
 else: 
 raise ValueError(f"unknown condition: {condition}") 
 alpha = np.clip(alpha + beta * (alpha_target - alpha), 0.01, 0.99) 
 prior_penalty = 0.5 * ((beta - mu_beta) / sigma_beta) ** 2  return nll + prior_penalty 
# ------------------------------------------------------------ # 3. FIT (L-BFGS-B, bounded, beta has weak prior) 
# ------------------------------------------------------------ 
def fit_agent(data, condition='baseline', n_couplings=4,  mu_beta=0.15, sigma_beta=0.2): 
 x0 = np.array([mu_beta, 0.5, 3.0]) 
 bounds = [(0.001, 0.6), (0.0, 1.0), (0.1, 20.0)] 
 res = minimize( 
 neg_log_likelihood, x0, 
 args=(data['actions'], data['outcomes'], 0.3,  n_couplings, condition, mu_beta, sigma_beta),  method='L-BFGS-B', 
 bounds=bounds,
 options={'maxiter': 400, 'ftol': 1e-6, 'gtol': 1e-5},  ) 
 beta_hat, h_hat, tau_hat = res.x 
 return dict(beta_hat=beta_hat, h_hat=h_hat, tau_hat=tau_hat,  nll=res.fun, success=res.success) 
# ------------------------------------------------------------ # 4. BLOCK BOOTSTRAP CREDIBLE INTERVAL FOR H 
# (still computed; no longer plotted) 
# ------------------------------------------------------------ 
def bootstrap_H(data, fit, n_boot=20, block=20, seed=0,  condition='baseline', n_couplings=4,  mu_beta=0.15, sigma_beta=0.2): 
 rng = np.random.default_rng(seed) 
 hs = [] 
 n = len(data['actions']) 
 n_blocks = max(1, n // block) 
 for _ in range(n_boot): 
 starts = rng.integers(0, max(1, n - block + 1), size=n_blocks) 
 idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n] 
 sub = dict(actions=data['actions'][idx], outcomes=data['outcomes'][idx]) 
 f = fit_agent(sub, condition=condition, n_couplings=n_couplings, 
 mu_beta=mu_beta, sigma_beta=sigma_beta)  hs.append(f['h_hat']) 
 return np.percentile(hs, [2.5, 50, 97.5]) 
# ------------------------------------------------------------ # 5. RECOVERY LOOP WITH EMPIRICAL-BAYES PRIOR UPDATE # ------------------------------------------------------------ 
def run_recovery(n_agents=60, condition='baseline', n_boot=20,  block=20, n_couplings=4, verbose=True):  rng = np.random.default_rng(7) 
 agents = []
 for i in range(n_agents): 
 beta_true = rng.uniform(0.02, 0.4) 
 h_true = rng.uniform(0, 1) 
 tau_true = rng.uniform(1.0, 6.0) 
 data = simulate_agent( 
 alpha0=0.3, beta=beta_true, h_true=h_true, tau=tau_true, 
 n_trials=200, n_couplings=n_couplings,  condition=condition, seed=i, 
 ) 
 agents.append(dict(beta_true=beta_true, h_true=h_true,  tau_true=tau_true, data=data)) 
 # ---- Stage 1: weak fixed prior beta ~ N(0.15, 0.2^2) ----  if verbose: 
 print("Stage 1: weak fixed prior beta ~ N(0.15, 0.2^2)")  for i, ag in enumerate(agents): 
 ag['fit1'] = fit_agent(ag['data'], condition=condition,  n_couplings=n_couplings, mu_beta=0.15, sigma_beta=0.2) 
 if verbose and (i + 1) % 10 == 0: 
 print(f" {i + 1}/{n_agents} stage-1 fits done") 
 # ---- Stage 2: empirical-Bayes update of the prior ----  betas1 = np.array([ag['fit1']['beta_hat'] for ag in agents])  mu_beta_eb = float(np.mean(betas1)) 
 sigma_beta_eb = float(max(np.std(betas1), 0.05))  if verbose: 
 print(f"Stage 2: empirical-Bayes prior beta ~ N({mu_beta_eb:.3f}, " 
 f"{sigma_beta_eb:.3f}^2)") 
 rows = [] 
 for i, ag in enumerate(agents): 
 fit = fit_agent(ag['data'], condition=condition,  n_couplings=n_couplings, 
mu_beta=mu_beta_eb, 
sigma_beta=sigma_beta_eb) 
 ci = bootstrap_H(ag['data'], fit, n_boot=n_boot, block=block, 
 seed=1000 + i, condition=condition,  n_couplings=n_couplings,
 mu_beta=mu_beta_eb, sigma_beta=sigma_beta_eb) 
 rows.append(dict( 
 beta_true=ag['beta_true'], beta_hat=fit['beta_hat'],  h_true=ag['h_true'], h_hat=fit['h_hat'],  tau_true=ag['tau_true'], tau_hat=fit['tau_hat'],  h_lo=ci[0], h_med=ci[1], h_hi=ci[2], 
 success=fit['success'], 
 )) 
 if verbose and (i + 1) % 5 == 0: 
 print(f" {i + 1}/{n_agents} stage-2 fits done "  f"(last: β̂={fit['beta_hat']:.3f}, Ĥ={fit['h_hat']:.3f}, " 
 f"τ̂={fit['tau_hat']:.3f})") 
 return rows, dict(mu_beta=mu_beta_eb, sigma_beta=sigma_beta_eb) 
# ------------------------------------------------------------ # 6. SUMMARY + PLOT 
# ------------------------------------------------------------ 
def safe_r(x, y): 
 x = np.asarray(x, dtype=float) 
 y = np.asarray(y, dtype=float) 
 if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:  return np.nan 
 return pearsonr(x, y)[0] 
def summarize_and_plot(rows, condition='baseline', prior_info=None): 
 beta_true = np.array([r['beta_true'] for r in rows])  beta_hat = np.array([r['beta_hat'] for r in rows])  h_true = np.array([r['h_true'] for r in rows])  h_hat = np.array([r['h_hat'] for r in rows])  tau_true = np.array([r['tau_true'] for r in rows])  tau_hat = np.array([r['tau_hat'] for r in rows]) 
 r_b = safe_r(beta_true, beta_hat) 
 r_h = safe_r(h_true, h_hat) 
 r_t = safe_r(tau_true, tau_hat)
 n_fail = sum(1 for r in rows if not r.get('success', True)) 
 print(f"\n{'=' * 55}") 
 print(f"RECOVERY SUMMARY (condition={condition}, N={len(rows)})") 
 if prior_info: 
 print(f" EB prior on β: N({prior_info['mu_beta']:.3f}, "  f"{prior_info['sigma_beta']:.3f}^2)")  print(f" β recovery: r = {r_b:.3f}") 
 print(f" H recovery: r = {r_h:.3f}") 
 print(f" τ recovery: r = {r_t:.3f}") 
 print(f" Optimizer failures: {n_fail}/{len(rows)}")  print(" Criterion: r ≥ 0.70 for β and H") 
 status = "PASS" if (np.isfinite(r_b) and np.isfinite(r_h)  and r_b >= 0.70 and r_h >= 0.70) else "FAIL" 
 print(f" Status: {status}") 
 print(f"{'=' * 55}") 
 fig, axes = plt.subplots(1, 3, figsize=(16, 5)) 
 axes[0].scatter(beta_true, beta_hat, alpha=0.5, s=15)  axes[0].plot([0, 0.4], [0, 0.4], 'r--', label='perfect')  axes[0].set_xlabel('True β'); axes[0].set_ylabel('Recovered β̂') 
 axes[0].set_title(f'β Recovery (r = {r_b:.3f})')  axes[0].legend(); axes[0].grid(True, alpha=0.3) 
 # H panel: plain scatter, no error bars 
 axes[1].scatter(h_true, h_hat, alpha=0.6, s=15)  axes[1].plot([0, 1], [0, 1], 'r--', label='perfect')  axes[1].set_xlabel('True H'); axes[1].set_ylabel('Recovered H') 
 axes[1].set_title(f'H Recovery (r = {r_h:.3f})')  axes[1].legend(); axes[1].grid(True, alpha=0.3) 
 axes[2].scatter(tau_true, tau_hat, alpha=0.5, s=15, color='green') 
 axes[2].plot([1, 6], [1, 6], 'r--', label='perfect')  axes[2].set_xlabel('True τ'); axes[2].set_ylabel('Recovered τ̂') 
 axes[2].set_title(f'τ Recovery (r = {r_t:.3f})')  axes[2].legend(); axes[2].grid(True, alpha=0.3)
 plt.tight_layout() 
 out = f'recovery_{condition}.png' 
 plt.savefig(out, dpi=300, bbox_inches='tight')  plt.show() 
 print(f"Saved {out}") 
 return dict(r_beta=r_b, r_h=r_h, r_tau=r_t) 
# ------------------------------------------------------------ # 7. ENTRY POINT 
# ------------------------------------------------------------ 
if __name__ == "__main__": 
 print("Running recovery: 60 agents, n_boot=20, n_couplings=4") 
 print("beta fit with bounded L-BFGS-B + weak empirical-Bayes hierarchical prior") 
 print("Estimated runtime: ~20-40 min on Colab free CPU\n") 
 rows, prior_info = run_recovery(n_agents=60, condition='baseline', 
 n_boot=20, n_couplings=4) 
 h_hat_all = np.array([r['h_hat'] for r in rows])  n_boundary = np.sum((h_hat_all <= 0.01) | (h_hat_all >= 0.99)) 
 print(f"\nBoundary pile-up: {n_boundary}/{len(h_hat_all)} h_hat near 0 or 1") 
 summarize_and_plot(rows, condition='baseline', prior_info=prior_info)
