'''
© 2026 Nokia
Licensed under the BSD 3-Clause License
SPDX-License-Identifier: BSD-3-Clause
'''

import torch



# %% Get parameters
def get_parameters(batch):

    # Numerology
    K_u         = batch['devAP_link'].num_users
    K_d         = batch['devAP_link'].num_devices
    M           = batch['devAP_link'].num_APs
    B           = batch.num_graphs

    # Signal strengths (users and devices)
    delta       = batch['devAP_link'].delta
    upsilon     = batch['devAP_link'].upsilon
    kappa       = batch['devAP_link'].kappa
    varkappa    = batch['devAP_link'].varkappa
    xi          = batch['devAP_link'].xi
    lambda_     = batch['devAP_link'].lambda_
    nu          = batch['devAP_link'].nu
    epsilon     = batch['devAP_link'].epsilon
    varepsilon  = batch['devAP_link'].varepsilon
    chi         = batch['devAP_link'].chi

    # Auxiliary parameters
    v           = batch['devAP_link'].v[0]
    mu          = batch['devAP_link'].mu[0]
    P_0         = batch['devAP_link'].P_0[0]
    psi         = batch['devAP_link'].psi[0]
    N           = batch['devAP_link'].N[0]

    if B == 1:
        input_mean_u    = batch['usrAP_link'].input_mean
        input_mean_d    = batch['devAP_link'].input_mean
        input_std_u     = batch['usrAP_link'].input_std
        input_std_d     = batch['devAP_link'].input_std
        output_mean_u   = batch['usrAP_link'].output_mean
        output_mean_d   = batch['devAP_link'].output_mean
        output_std_u    = batch['usrAP_link'].output_std
        output_std_d    = batch['devAP_link'].output_std
        return input_mean_u, input_mean_d, input_std_u, input_std_d, \
                output_mean_u, output_mean_d, output_std_u, output_std_d, \
                    delta, upsilon, kappa, varkappa, xi, lambda_, nu, epsilon, varepsilon, chi, \
                        v, mu, P_0, psi, N, K_u, K_d, M, B

    num_input_nodes_u   = M*K_u
    num_input_nodes_d   = M*K_d
    num_output_nodes_u  = K_u
    num_output_nodes_d  = K_d

    input_mean_u  = torch.cat([
        batch['usrAP_link'].input_mean[i].repeat(num_input_nodes_u[i], 1)
        for i in range(B)
        ], dim=0)
    input_std_u  = torch.cat([
        batch['usrAP_link'].input_std[i].repeat(num_input_nodes_u[i], 1)
        for i in range(B)
        ], dim=0)
    input_mean_d  = torch.cat([
        batch['devAP_link'].input_mean[i].repeat(num_input_nodes_d[i], 1)
        for i in range(B)
        ], dim=0)
    input_std_d  = torch.cat([
        batch['devAP_link'].input_std[i].repeat(num_input_nodes_d[i], 1)
        for i in range(B)
        ], dim=0)
    output_mean_u  = torch.cat([
        batch['usrAP_link'].output_mean[i].repeat(num_output_nodes_u[i], 1)
        for i in range(B)
        ], dim=0)
    output_std_u  = torch.cat([
        batch['usrAP_link'].output_std[i].repeat(num_output_nodes_u[i], 1)
        for i in range(B)
        ], dim=0)
    output_mean_d  = torch.cat([
        batch['devAP_link'].output_mean[i].repeat(num_output_nodes_d[i], 1)
        for i in range(B)
        ], dim=0)
    output_std_d  = torch.cat([
        batch['devAP_link'].output_std[i].repeat(num_output_nodes_d[i], 1)
        for i in range(B)
        ], dim=0)

    return input_mean_u, input_mean_d, input_std_u, input_std_d, \
              output_mean_u, output_mean_d, output_std_u, output_std_d, \
                delta, upsilon, kappa, varkappa, xi, lambda_, nu, epsilon, varepsilon, chi, \
                    v, mu, P_0, psi, N, K_u, K_d, M, B


# %% Deprocess parameters
def deprocess_data(batch, yu_hat, yd_hat):

    _, _, _, _, output_mean_u, output_mean_d, output_std_u, output_std_d, \
        delta, upsilon, kappa, varkappa, xi, lambda_, nu, epsilon, varepsilon, chi, \
            v, mu, P_0, psi, N, K_u, K_d, _, B = get_parameters(batch)

    # Labels/targets
    yu      = batch['usrAP_link'].y
    yd      = batch['devAP_link'].y

    # Deprocess the data
    eps     = 0 # 1e-6
    yu      = yu*(output_std_u + eps) + output_mean_u
    yd      = yd*(output_std_d + eps) + output_mean_d
    yu_hat  = yu_hat*(output_std_u + eps) + output_mean_u
    yd_hat  = yd_hat*(output_std_d + eps) + output_mean_d

    return yu_hat, yd_hat, yu, yd, \
        delta, upsilon, kappa, varkappa, xi, \
            lambda_, nu, epsilon, varepsilon, chi, \
                v, mu, P_0, psi, N, K_u, K_d, B


# %% Compute EE (mMTC+)
def compute_energy_efficiency(p, q, lambda_, nu, epsilon, varepsilon, chi, v, mu, P_0, psi, N, K_d, minimum):

    C       = torch.zeros(K_d, 1, device=q.device)
    D       = torch.zeros(K_d, 1, device=q.device)
    SINR    = torch.zeros(K_d, 1, device=q.device)

    for d in range(K_d):
        k       = torch.arange(K_d, device=q.device)
        k       = k[k != d]
        num     = q[d]*lambda_[d]
        den     = q[d]*nu[d] + torch.sum(q[k]*epsilon[d,k].T.reshape(-1,1)) + \
                    torch.sum(p*varepsilon[d,:].T.reshape(-1,1)) + chi[d]
        SINR[d] = num/den
        C[d]    = torch.log2(1 + num/den)
        D[d]    = torch.sqrt(2*num/(num + den))

    R       = C - v*D
    R       = (psi/N)*R.real
    EE      = R/(mu*q + P_0)
    if minimum:
        EE  = EE.min().unsqueeze(0)

    return EE/1e6, SINR.min().unsqueeze(0), R.min().unsqueeze(0)/1e3


# %% Compute data rate (eMBB+)
def compute_data_rate(p, q, delta, upsilon, kappa, varkappa, xi, psi, K_u):

    C       = torch.zeros(K_u, 1, device=p.device)

    for u in range(K_u):
        k       = torch.arange(K_u, device=p.device)
        k       = k[k != u]
        num     = p[u]*delta[u]
        den = p[u]*upsilon[u] + torch.sum(p[k]*kappa[u,k].T.reshape(-1,1)) + \
            torch.sum(q*varkappa[u,:].T.reshape(-1,1)) + xi[u]
        C[u]    = torch.log2(1 + num/den)

    R       = psi*C.real

    return R.min().unsqueeze(0)/1e6


# %% Get EE (mMTC+)
def get_energy_efficiency(batch, yu_hat, yd_hat, minimum):
    device = yu_hat.device

    yu_hat, yd_hat, yu, yd, \
        delta, upsilon, kappa, varkappa, xi, \
            lambda_, nu, epsilon, varepsilon, chi, \
                v, mu, P_0, psi, N, K_u, K_d, B = deprocess_data(batch, yu_hat,
                                                                 yd_hat)

    if B == 1:
        idx_u = [0, K_u]
        idx_d = [0, K_d]
    else:
        idx_u = torch.cat((torch.zeros(1, dtype=torch.int, device=device),
            torch.cumsum(K_u, 0)),0)
        idx_d = torch.cat((torch.zeros(1, dtype=torch.int, device=device),
            torch.cumsum(K_d, 0)),0)

    if minimum:
        EE_hat  = torch.zeros(B, 1, device=device)
        EE      = torch.zeros(B, 1, device=device)
    else:
        EE_hat  = torch.zeros(idx_d[-1], 1, device=device)
        EE      = torch.zeros(idx_d[-1], 1, device=device)
    SINR_hat    = torch.zeros(B, 1, device=device)
    SINR        = torch.zeros(B, 1, device=device)
    Rd_hat      = torch.zeros(B, 1, device=device)
    Rd          = torch.zeros(B, 1, device=device)
    Ru_hat      = torch.zeros(B, 1, device=device)
    Ru          = torch.zeros(B, 1, device=device)
    for i in range(B):
        delta_i         = torch.as_tensor(delta[i], device=device)
        upsilon_i       = torch.as_tensor(upsilon[i], device=device)
        kappa_i         = torch.as_tensor(kappa[i], device=device)
        varkappa_i      = torch.as_tensor(varkappa[i], device=device)
        xi_i            = torch.as_tensor(xi[i], device=device)
        lambda_i        = torch.as_tensor(lambda_[i], device=device)
        nu_i            = torch.as_tensor(nu[i], device=device)
        epsilon_i       = torch.as_tensor(epsilon[i], device=device)
        varepsilon_i    = torch.as_tensor(varepsilon[i], device=device)
        chi_i           = torch.as_tensor(chi[i], device=device)

        if minimum:
            ind_EE      = i
        else:
            ind_EE      = slice(idx_d[i], idx_d[i + 1])

        # Predictions
        EE_hat[ind_EE], SINR_hat[i], Rd_hat[i] \
                        = compute_energy_efficiency(
                            yu_hat[idx_u[i]:idx_u[i + 1]], yd_hat[idx_d[i]:idx_d[i + 1]],
                            lambda_i, nu_i, epsilon_i, varepsilon_i, chi_i,
                            v, mu, P_0, psi, N, K_d[i], minimum)
        Ru_hat[i]       = compute_data_rate(
                            yu_hat[idx_u[i]:idx_u[i + 1]], yd_hat[idx_d[i]:idx_d[i + 1]],
                            delta_i, upsilon_i, kappa_i, varkappa_i, xi_i,
                            psi, K_u[i])

        # Labels/targets
        EE[ind_EE], SINR[i], Rd[i], \
                        = compute_energy_efficiency(
                            yu[idx_u[i]:idx_u[i + 1]], yd[idx_d[i]:idx_d[i + 1]],
                            lambda_i, nu_i, epsilon_i, varepsilon_i, chi_i,
                            v, mu, P_0, psi, N, K_d[i], minimum)
        Ru[i]           = compute_data_rate(
                            yu[idx_u[i]:idx_u[i + 1]], yd[idx_d[i]:idx_d[i + 1]],
                            delta_i, upsilon_i, kappa_i, varkappa_i, xi_i,
                            psi, K_u[i])

    return EE_hat, EE, SINR_hat, SINR, Rd_hat, Rd, Ru_hat, Ru
