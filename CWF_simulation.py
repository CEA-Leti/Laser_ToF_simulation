#-*- coding: utf-8 -*-
"""
--------------------------------
Creation date: 2026-07-17
Author: Cyrielle Martin
--------------------------------

File description:
    This file countains functions to simulate laser-ToF photocurrent, based on the resolution of the Poisson equation in 1D, the carriers drift equation and Ramo's theorem.
    It takes as input the charge created inside the material by the laser, and the material's parameters such as its thickness, the laser spot size and its dielectric constant.

"""


import numpy as np

# Initialization : charge creation inside the material.
def charge_initialization(nx, dx, n_charge, absorption_depth_m):
    """
    Charge carriers' creation inside the material follows an exponential that depends on the laser absorption depth.
    
    Inputs :
        * n_charge : number of carriers photogenerated inside the material.
        * absorption_depth_m : laser wavelength absorption length inside the material [m]
        * nx, dx : number of spatial division and spatial step size [µm] to build the mesh grid

    Output :
        * The spatial distribution of the carriers n_free at the initialization step.
    """

    alpha = 1.0 / absorption_depth_m
    
    # Spatial grid creation
    x_grid = np.linspace(0, nx*dx, nx)

    # Generation profile
    n_profile = np.exp(-alpha * x_grid)

    # Normalization step to insure charge conservation
    integral_profil = np.sum(n_profile * dx)
    factor = n_charge / integral_profil
    n_free = n_profile * factor

    return n_free


# Electric field : Poisson equation in 1D resolution with finite differences.
def compute_electric_field(n_free, n_trapped, V, eps, A, e, nx, dx):
    """ 
    Computation of the internal electric field by the resolution of Poisson equation in 1D.
    
    Inputs :
        * n_free, n_trapped : free carriers spatial distribution, trapped carriers spatial distribution [nbr of carriers]
        * V : applied potential [V]
        * eps : dielectric constant of the material eps_r x vaccuum permittivity esp_0 [F.m^-1]
        * A : effective laser spot surface on the material [m^-2]
        * e : elementary charge [J]
        * nx, dx : number of spatial division and spatial step size [µm] to build the mesh grid

    Output :
        * The spatial distribution of the electric field E.
    """

    #  Charge density in C.m^-3
    rho = (n_free + n_trapped) * e / A  
    
    # Lagrangian matrix M for the finite differences
    dim = nx - 2
    M = np.zeros((dim, dim))
    for i in range(dim):
        M[i, i] = -2.0
        if i > 0: M[i, i-1] = 1.0
        if i < dim - 1: M[i, i+1] = 1.0
            
    # Poisson equation in 1D : d2phi / dx^2 = -rho/eps 
    B = - (rho[1:-1] / eps) * (dx**2)
    B[0] -= V 
    
    # phi = electric potential
    # phi_i-1 - 2phi_i + phi_i+1 / Delta x2  = - rho_i / eps
    phi_interior = np.linalg.solve(M, B) # M·phi = B
    phi = np.zeros(nx)

    # Border conditions
    phi[0] = V
    phi[-1] = 0.0
    phi[1:-1] = phi_interior
    
    # E = - grad phi
    E = np.zeros(nx)
    for i in range(1, nx-1):
        E[i] = (phi[i-1] - phi[i+1]) / (2 * dx)
    
    # Border conditions
    E[0] = (phi[0] - phi[1]) / dx
    E[-1] = (phi[-2] - phi[-1]) / dx
    
    return E


# Cubic Interpolation Polynomial : computes the number of charge carriers for each point in time and space.
def cip_step_constrained(n, v, dx, dt):
    """ 
    Implementation of the CIP method. A polynom of order 3 is solved with the values of n_i, n_(i+1) and their derivatives.
    
    Inputs :
        * n : charge carrier spatial distribution [nbr of carriers]
        * v : mobility [cm^2.V^-1.s^-1]
        * dx : spatial step size [µm]
        * dt : time step stize [s]
    
    Output :
        * n_new : charge carrier spatial distribution after the displacement [1D array with nbr of carriers]
    """
    # Spatial mesh grid creation
    nx = len(n)
    n_new = np.zeros(nx)
    dn = np.zeros(nx)
    for i in range(1, nx-1):
        dn[i] = (n[i+1] - n[i-1]) / (2.0*dx)
    dn[0] = (n[1] - n[0]) / dx
    dn[nx-1] = (n[nx-1] - n[nx-2]) / dx

    # Interpolation to get the charge carriers' location after displacement
    for j in range(nx):
        x_orig = j*dx - v[j]*dt
        if x_orig < 0.0: continue
        if x_orig >= (nx-1)*dx: continue

        i0 = int(x_orig / dx)
        if i0 >= nx - 1: i0 = nx - 2
        # Displacement at the new position
        xi = (x_orig - i0*dx) / dx

        # 4 constraints to solve the 3rd polynom : P(0), P(1), P'(0) et P'(1)
        f_i = n[i0]; f_ip1 = n[i0+1]    
        g_i = dn[i0]; g_ip1 = dn[i0+1]  
        a0 = f_i
        a1 = g_i * dx
        a2 = 3.0*(f_ip1 - f_i) - 2.0*g_i*dx - g_ip1*dx
        a3 = -2.0*(f_ip1 - f_i) + g_i*dx + g_ip1*dx
        
        # P(xi) determination
        val = a0 + a1*xi + a2*xi**2 + a3*xi**3
        if val < 0.0: val = 0.0
        # New carrier distribution evaluated at xi
        n_new[j] = val  
        
    return n_new


# Solver to implement the interpolation : computes the complete evolution in time.
def solver_CIP(nt, nx, dt_array, n_free, n_trapped, dx, tau_trap, tau_detrap, mu, V, eps, A, e):
    """ 
    Function that computes the cubic interpolation polynomial for each time step.
    Loops for each time the computation of the electric field, of the carriers speed v = µ x E
    
    Inputs :
        * nt, nx : number of divisions for time vector and spatial vector.
        * n_free, n_trapped : free carriers spatial distribution, trapped carriers spatial distribution [nbr of carriers]
        * dt_array, dx : time step size [s], spatial step size [µm]
        * tau_trap, tau_detrap : time constants for trapping and detrapping mechanisms [s]. if egals to -np.inf, then no trap is considered.
        * mu : carriers mobility [cm^2.V^-1.s^-1]
        * V : applied potential [V]
        * eps : dielectric constant of the material eps_r x vaccuum permittivity esp_0 [F.m^-1]
        * A : effective laser spot surface on the material [m^-2]
        * e : elementary charge [J]
        * nx, dx : number of spatial division and spatial step size [µm] to build the mesh grid

    Outputs :
        * n_free_xt : array with for each time and each point in space the number of carriers.
        * n_trapped_xt : array with the trapped carriers for each time and each point in space.
        * total_charge_t : sums the trapped and free carriers to check the charge conservation and that no artificial carriers are created.
    """
    # Charge carriers matrixes initialization
    n_free_xt = np.zeros((nx, nt))
    n_trapped_xt = np.zeros((nx, nt))
    total_charge_t = np.zeros(nt)
    n_free_xt[:, 0] = n_free.copy()
    n_trapped_xt[:, 0] = n_trapped.copy()
    total_charge_t[0] = np.sum(n_free + n_trapped) * dx

    for it in range(1, nt):
        dt_target = dt_array[it-1]
        
        E = compute_electric_field(n_free, n_trapped, V,eps, A, e, nx, dx)
        v = mu * E
        v_max = np.max(np.abs(v)) + 1e-12
        
        dt_cfl = 1.0 * dx / v_max 
        n_sub = int(np.ceil(dt_target / dt_cfl))
        n_sub = max(1, min(n_sub, 500))
        dt = dt_target / n_sub

        for k in range(n_sub):
            E = compute_electric_field(n_free, n_trapped, V, eps, A, e, nx, dx)
        
            # If too many carriers, the electric field can become 0, to prevent numerical error, we use a minimum field of 1e-05 V/m 
            E = np.maximum(E, 1e-5) 
            
            v = mu * E
            
            # Charge conservation & exit of the charge at the collection electrode
            charge_before_collection = np.sum(n_free) * dx
            n_new = cip_step_constrained(n_free, v, dx, dt)
            charge_after_transport = np.sum(n_new) * dx
            if charge_after_transport > 0:
                n_new = n_new * (charge_before_collection / charge_after_transport)
            # collection => exit of the carriers
            n_free = n_new
            n_free[nx-1] = 0.0

            # Implementation of the trapping / detrapping term
            if tau_trap > 0:
                trap_rate = dt / tau_trap
                detrap_rate = dt / tau_detrap
                trans_to_trap = n_free * trap_rate
                trans_to_free = n_trapped * detrap_rate
                n_free += (trans_to_free - trans_to_trap)
                n_trapped += (trans_to_trap - trans_to_free)
        
        n_free_xt[:, it] = n_free.copy()
        n_trapped_xt[:, it] = n_trapped.copy()
        total_charge_t[it] = np.sum(n_free + n_trapped) * dx

    return n_free_xt, n_trapped_xt, total_charge_t

# ToF photocurrent : uses Ramo's theorem to compute the induced photocurrent.
def induced_photocurrent(t_exp, n_initial, nx, V, L, mu, tau_trap, tau_detrap, eps, A, e):
    """ 
    Calculation of the ToF photocurrent over time using Ramo's theorem.
    
    Inputs : 
        * t_exp : time vector [s]
        * n_initial : number of charge carriers created inside the material by the laser.
        * nx : number of divisions for the spatial vector.
        * tau_trap, tau_detrap : time constants for trapping and detrapping mechanisms [s]. if egals to -np.inf, then no trap is considered.
        * mu : carriers mobility [cm^2.V^-1.s^-1]
        * V : applied potential [V]
        * eps : dielectric constant of the material eps_r x vaccuum permittivity esp_0 [F.m^-1]
        * A : effective laser spot surface on the material [m^-2]
        * e : elementary charge [J]
    
    Outputs :
        * n_free_xt : array with for each time and each point in space the number of carriers.
        * n_trapped_xt : array with trapped carriers population in time and space.
        * total_charge_t : sums the trapped and free carriers to check the charge conservation and that no artificial carriers are created.
        * I_t : ToF photocurrent overtime [A]
        * x : spatial vector
        * E : electric field

    """
    # Time and space vectors creation
    nt = len(t_exp)
    dt_array = np.diff(t_exp)
    x = np.linspace(0, L, nx)
    dx = x[1] - x[0]
    
    # The traps are considered empty at the initialization
    n_trapped = np.zeros(nx)

    # Absorption length determination : to find in the literature depending on the material absorption length at a given excitation wavelength
    depth = 5e-6
    
    # Initialization
    n_free = charge_initialization(nx, dx, n_initial, absorption_depth_m=depth)
    I_t = np.zeros(nt)

    # Update of the charge densities overtime
    n_free_xt, n_trapped_xt, total_charge_t = solver_CIP(nt, nx, dt_array, n_free, n_trapped, dx,
                                       tau_trap, tau_detrap, mu, V, eps, A, e)
    
    # Loop over time to sum carriers contribution : 
    for it in range(nt):
        n_free_tmp = n_free_xt[:, it]
        E = compute_electric_field(n_free_tmp, n_trapped, V, eps, A, e, nx, dx)
        E = np.maximum(E, 1e-05) 
        current_density_integral = np.sum(n_free_tmp * (mu * E)) * dx
        I_t[it] = (e / L) * current_density_integral 
    
    return I_t, x, n_free_xt, E, n_trapped_xt, total_charge_t



