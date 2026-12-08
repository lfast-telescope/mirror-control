"""
Utility functions for Zernike polynomial analysis
Ideally this should be agnostic of wavefront sensing method
"""
import numpy as np
import matplotlib.pyplot as plt

def return_coef(C,coef_array):
    #Print out the amplitudes of Zernike polynomials
    try:
        for coef in coef_array:
            print('Z' + str(coef) + ' is ' + str(round(C[2][coef] * 1000)) + 'nm')
    except:
        print('Z' + str(coef_array) + ' is ' + str(round(C[2][coef_array] * 1000)) + 'nm')

def return_zernike_nl(order, print_output = True):
    #Create list of n,m Zernike indicies
    n_holder = []
    l_holder = []
    coef = 0
    for n in np.arange(0,order+1):
        for l in np.arange(-n,n+1,2):
            if print_output:
                print('Z' + str(coef) + ': ' + str(n) + ', ' + str(l))
                coef += 1
            n_holder.append(n)
            l_holder.append(l)
            
    return n_holder,l_holder

def radially_symmetric_indices(n_modes):
    #0-based column indices among the first n_modes Zernike terms with m=0 (piston, defocus, spherical family)
    order = 0
    n_list, l_list = return_zernike_nl(order, print_output=False)
    while len(l_list) < n_modes:
        order += 1
        n_list, l_list = return_zernike_nl(order, print_output=False)
    return [i for i in range(n_modes) if l_list[i] == 0]

def calculate_error_per_order(M,C,Z):
    n,l = return_zernike_nl(12,print_output = False)
    error = []
    
    remove_coef = [0,1,2,4]
    updated_surface = remove_modes(M,C,Z,remove_coef)
    
    vals = updated_surface[~np.isnan(updated_surface)]*1000
    rms = np.sqrt(np.sum(np.power(vals,2))/len(vals))

    coef = np.power(C[2]*1000,2)
    
    list_orders = np.arange(2,13)
    output_order = list_orders.copy()
    for order in list_orders:
        args = np.where(n==order)
        flag = np.where(args[0] < len(C[2]))
        if len(flag[0]) != 0:
            subset = coef[args]
            error.append(np.sqrt(np.sum(subset)))
            if False:
                print('Order ' + str(order) + ' has ' + str(error[-1]))
        elif len(output_order) == len(list_orders):
            output_order = np.arange(2,order)
                
    residual = np.sqrt(rms**2 - np.sum(np.power(error,2)))
    
    plt.bar(output_order,error)
    plt.bar(np.max(output_order+1),residual)
    plt.xlabel('Zernike order')
    plt.ylabel('rms wavefront error (nm)')
    plt.title('Zernike amplitude per order')
    plt.legend(['Fitted error', 'Higher order residual'])
    return error, residual

def get_M_and_C(avg_ref, Z):
    #Compute M and C surface height variables that are used for Zernike analysis
    #M is a flattened surface map; C is a list of Zernike coefficients
    M = avg_ref.flatten(), avg_ref
    C = Zernike_decomposition(Z, M, -1)  #Zernike fit
    return M, C

def Zernike_decomposition(Z,M,n):
    
    Z_processed = Z[0].copy()[:,0:n]
    Z_processed[np.isnan(Z_processed)] = 0  #replaces NaN's with 0's
    
    if type(M) == tuple:
        M_processed = M[0].copy()
    else:
        M_processed = M.copy().ravel()
    M_processed[np.isnan(M_processed)] = 0  #replaces NaN's with 0's
    
    Z_t = Z_processed.transpose() #
    
    A = np.dot(Z_t,Z_processed) #
    
    A_inv = np.linalg.inv(A) #
    
    B = np.dot(A_inv,Z_t)       #
    
    Zernike_coefficients = np.dot(B,M_processed) #Solves matrix equation:  Zerninke coefficients = ((Z_t*Z)^-1)*Z_t*M
    
    Surf = np.dot(Z[1][:,:,0:n],Zernike_coefficients) #Calculates best fit surface to Zernike modes
    
    return Surf.flatten(),Surf,Zernike_coefficients #returns the vector containing Zernike coefficients and the generated surface in tuple form       

def remove_modes(M,C,Z,remove_coef):
    #Remove Zernike modes from input surface map
    removal = M[1]*0
    for coef in remove_coef:
        term = (Z[1].transpose(2,0,1)[coef])*C[2][coef]
        removal += term
        
        if False: #Plot the removal terms for sanity
            plt.imshow(term)
            plt.title(coef+1)
            plt.show()
    Surf = M[1] - removal
    return Surf

def return_zernike_name(coef):
    #Return name of input Zernike polynomial; use numbering in "return_zernike_nl"
    if coef == 0:
        name = 'Piston'
    elif coef == 1:
        name = 'Tip'
    elif coef == 2:
        name = 'Tilt'
    elif coef == 3:
        name = 'Astigmatism'
    elif coef == 4:
        name = 'Defocus'
    elif coef == 5:
        name = 'Oblique Astigmatism'
    elif coef == 6:
        name = 'Trefoil'
    elif coef == 7:
        name = 'Vertical Coma'
    elif coef == 8:
        name = 'Horizontal Coma'
    elif coef == 9:
        name = 'Horizontal Trefoil'
    elif coef == 10:
        name = 'Quatrefoil'
    elif coef == 12:
        name = 'Primary spherical'
    elif coef == 14:
        name = 'Horizontal Quatrefoil'
    elif coef == 24:
        name = 'Secondary spherical'
    elif coef == 40:
        name = 'Tertiary spherical'
    elif coef == 60:
        name = 'Quatenary spherical'
    elif coef == 84:
        name = 'Quinary spherical'
    else:
        name = None
    return name


# Standard mapping from Noll (1976) indices (1-based, Z1..Z36) to ANSI/OSA indices (0-based)
# used by General_zernike_matrix.
NOLL_TO_ANSI_36 = [
    0,   # Noll 1 (0, 0)   Piston
    2,   # Noll 2 (1, 1)   Tilt X
    1,   # Noll 3 (1, -1)  Tip Y
    4,   # Noll 4 (2, 0)   Defocus
    3,   # Noll 5 (2, -2)  Oblique Astigmatism 45°
    5,   # Noll 6 (2, 2)   Vertical Astigmatism 0°
    7,   # Noll 7 (3, -1)  Vertical Coma
    8,   # Noll 8 (3, 1)   Horizontal Coma
    6,   # Noll 9 (3, -3)  Vertical Trefoil
    9,   # Noll 10 (3, 3)  Oblique Trefoil
    12,  # Noll 11 (4, 0)  Primary Spherical
    13,  # Noll 12 (4, 2)  Secondary Vertical Astigmatism
    11,  # Noll 13 (4, -2) Secondary Oblique Astigmatism
    14,  # Noll 14 (4, 4)  Tetrafoil X
    10,  # Noll 15 (4, -4) Tetrafoil Y
    18,  # Noll 16 (5, 1)  Secondary Horizontal Coma
    17,  # Noll 17 (5, -1) Secondary Vertical Coma
    19,  # Noll 18 (5, 3)
    16,  # Noll 19 (5, -3)
    20,  # Noll 20 (5, 5)
    15,  # Noll 21 (5, -5)
    24,  # Noll 22 (6, 0)  Secondary Spherical
    23,  # Noll 23 (6, -2)
    25,  # Noll 24 (6, 2)
    22,  # Noll 25 (6, -4)
    26,  # Noll 26 (6, 4)
    21,  # Noll 27 (6, -6)
    27,  # Noll 28 (6, 6)
    31,  # Noll 29 (7, -1)
    32,  # Noll 30 (7, 1)
    30,  # Noll 31 (7, -3)
    33,  # Noll 32 (7, 3)
    29,  # Noll 33 (7, -5)
    34,  # Noll 34 (7, 5)
    28,  # Noll 35 (7, -7)
    35,  # Noll 36 (7, 7)
]


def ansi_to_noll_coefficients(c_ansi: np.ndarray, max_modes: int = 36) -> np.ndarray:
    """
    Convert Zernike expansion coefficients from ANSI/OSA ordering (output by General_zernike_matrix)
    to Noll (1976) ordering (Z1..Z_max).

    Args:
        c_ansi: 1D array of ANSI coefficients.
        max_modes: Number of output Noll modes (default 36).

    Returns:
        1D array of length max_modes in Noll order (index 0 is Noll Z1, index 4 is Noll Z5, etc.).
    """
    c_arr = np.asarray(c_ansi, dtype=np.float64)
    n_out = min(max_modes, len(NOLL_TO_ANSI_36))
    c_noll = np.zeros(n_out, dtype=np.float64)

    for noll_idx in range(n_out):
        ansi_idx = NOLL_TO_ANSI_36[noll_idx]
        if ansi_idx < len(c_arr):
            c_noll[noll_idx] = c_arr[ansi_idx]

    return c_noll


def noll_to_ansi_coefficients(c_noll: np.ndarray, n_ansi_modes: int = 45) -> np.ndarray:
    """
    Convert Zernike expansion coefficients from Noll (1976) ordering (Z1..Z_k)
    to ANSI/OSA ordering used by General_zernike_matrix.

    Args:
        c_noll: 1D array of Noll coefficients.
        n_ansi_modes: Number of ANSI output modes.

    Returns:
        1D array of length n_ansi_modes in ANSI order.
    """
    c_arr = np.asarray(c_noll, dtype=np.float64)
    c_ansi = np.zeros(n_ansi_modes, dtype=np.float64)

    for noll_idx in range(min(len(c_arr), len(NOLL_TO_ANSI_36))):
        ansi_idx = NOLL_TO_ANSI_36[noll_idx]
        if ansi_idx < n_ansi_modes:
            c_ansi[ansi_idx] = c_arr[noll_idx]

    return c_ansi


def synthesize_zernike_surface(Z_3d: np.ndarray, c_noll: np.ndarray) -> np.ndarray:
    """
    Synthesize a 2D surface from Noll Zernike coefficients on the Z_3d grid.

    Args:
        Z_3d: 3D array of shape (grid, grid, n_modes) from General_zernike_matrix (e.g. Z[1]).
        c_noll: 1D array of Noll Zernike coefficients in the desired units (e.g. um or nm).

    Returns:
        2D array of shape (grid, grid) containing the synthesized modal surface.
    """
    n_modes = Z_3d.shape[2]
    c_ansi = noll_to_ansi_coefficients(c_noll, n_ansi_modes=n_modes)
    return np.dot(Z_3d, c_ansi)

