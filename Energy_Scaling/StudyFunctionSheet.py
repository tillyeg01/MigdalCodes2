"""
Created on Mon Feb  3 15:45:45 2025

Function sheet for the Study looking to get a number for expected migdal events

@author: tilly
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.integrate import trapz
import pandas as pd
import time


def LindhardFormula(xs,a,b,c):
    '''Functional form for quenching'''
    return (xs**a / (b + xs**a)) - c/xs


def variable_gaussian_convolve(x, y, sigma_func):
    """
    Convolve y(x) with a Gaussian kernel whose sigma varies with x.

    Parameters:
    - x: array-like, independent variable.
    - y: array-like, function values.
    - sigma_func: function or array-like, provides sigma as a function of x.

    Returns:
    - y_smooth: Smoothed y values.
    """
    y_smooth = np.zeros_like(y)
    
    for i in range(len(x)):
        sigma = sigma_func(x[i]) if callable(sigma_func) else sigma_func[i]
        if sigma == np.inf or sigma == -np.inf:
            width = 0
        else:
            width = int(3 * sigma)  # Define neighborhood (3-sigma rule)
        
        # Select local neighborhood
        x_local = x[max(0, i - width): min(len(x), i + width)]
        y_local = y[max(0, i - width): min(len(x), i + width)]
        
        # Compute Gaussian weights
        weights = np.exp(-0.5 * ((x_local - x[i]) / sigma) ** 2)
        weights /= weights.sum()
        
        # Apply weighted sum
        y_smooth[i] = np.sum(y_local * weights)
    
    return y_smooth




def apply_quenching(raw_theory_curve, quench_table, dE = 1, show = False, TC = np.zeros((2,2)), scale = 1, inte = False):
    """
    Apply quenching to the raw theory heatmap based on a quench table.

    Args:
        raw_theory_heatmap (np.ndarray): A 1D array with E_NR spacing of 1 keV starting at 0.
        quench_table (pd.DataFrame): Loaded in pd array that contains Energy and Quenching factor.
        dE: stepsize of the raw_theory_curve in keV
        show: displays curves unquenched and quenched to check
        TC: Tim's quenched curve
    Returns:
        quenched_map (np.ndarray): The quenched heatmap.
        wholenos (list): A list of whole number mappings.
    """
    if inte:
        print(f'Original Integral: {np.sum(raw_theory_curve)*dE}')   
    
    # Define the Energies for the spline
    num_points = len(raw_theory_curve)
    Ers = np.arange(0, num_points*dE) ## Energy in keVr
    quench_spline = CubicSpline(quench_table["x"], scale*quench_table[" y"]) ## x = Energy, y = Quenching Factor
    quench_er = quench_spline(Ers)  # Spline interpolation of the quenching factor
    Ees = Ers*quench_er ## Energy in keVee
        
    
    dErs = np.gradient(Ers)
    dQdE_r = np.gradient(quench_er) / dErs  # Derivative of quench (keVr)
    iys_r = quench_er + (Ers * dQdE_r)  # DEe/DEr according to Jacobian
    DErDEe_r = 1.0 / iys_r  # Conversion factor from one bin in quench to N bins in original -> in spacing of 1 keVr
        
    
    # Fill out the raw_theory_curve to make it 1 keVr spacing
    if dE > 1:
        xvals = np.arange(0,dE*num_points,dE)
        theory_spline_r = CubicSpline(xvals, raw_theory_curve) ## 
        theory_curve_r = theory_spline_r(Ers)  # Spline interpolation of the map so that it's 1keV between indices
    elif dE == 1:
        theory_curve_r = raw_theory_curve
    else:
        raise ValueError('dE must be > or = 1. Otherwise I need to write more code. ')
        
    dNdEee_Er = DErDEe_r*theory_curve_r ## Quenched curve as a function of keVr
    # Er_fxn_Eee = np.interp(np.arange(0,num_points*dE,dE),Ees,Ers) ## Get Er as a function of Eee
    Er_fxn_Eee = np.interp(np.arange(0,len(theory_curve_r)),Ees,Ers) ## Get Er as a function of Eee
    quenched_curve = np.interp(Er_fxn_Eee,Ers,dNdEee_Er)  ## Quenched curve as a function of Eee
    
    ## Er_fxn_Eee flattens at a point in the high energys (I don't know exactly why
    ## I assume it's due to an end of the quenching curve?)
    ## Let's set these to zero for now
    mask = (np.gradient(Er_fxn_Eee) != 0)
    quenched_curve = quenched_curve*mask
    if inte:
        print(f'New Integral: {np.sum(quenched_curve)*np.mean(np.diff(Ers))}')

    if show: 
        fig,(a1,a2,a3) = plt.subplots(3,1, figsize=(15,9.5),sharex = True)
        # a1.plot(Ers,quench_spline(Ers), label = 'quenchspline')
        # a1.plot(Ers,Ees, label = 'E mapping')
        # a1.plot(Ers,dQdE_r,label = 'dQdE_r')
        # a1.plot(Ers,DErDEe_r,label = 'DErDEe_r')
        # a1.plot(Ers,theory_curve_r, label = 'theory')
        # a1.plot(Ers,dNdEee_Er, label = 'quench_R')
        # a1.legend()
        a1.plot(np.diff(Er_fxn_Eee))
    
        a2.plot(theory_curve_r,color = 'k')
        a2.set(yscale = 'log',ylim = (1E-4,1E-2),xlim = (0,len(theory_curve_r)),title = 'Original Spectrum')
        a2.grid(True)
        
    
        a3.vlines(quench_spline(len(theory_curve_r))*len(theory_curve_r),1E-4,1E-2,color='magenta',linewidth = 5,label = 'QF*Endpoint')
        a3.plot(quenched_curve,color='k', label = 'Calculated Curve')
        a3.set(yscale = 'log',ylim = (1E-4,1E-2),xlim = (0,len(theory_curve_r)),title = 'My Quenched Spectrum')
        a3.grid(True)
        a3.vlines(len(theory_curve_r),1E-4,1E-2,color = 'red',linewidth = 5,label = 'Endpoint')
    
        a3.plot(TC.T[0],TC.T[1],':',color='k',label = 'Tims Quenched')
        a3.legend()

    return quenched_curve



def Apply_Resolution(Energy,NRSpec, A = 0.125, B = 0.8, C = 0.1, pad = 200):
    '''
    Apply some form of energy resolution smearing to the data with an energy 
    dependence on sigma. A is a scaling factor for the poissonian energy
    resolution spectrum.
    '''
    ## Extend the data so that there's room to expand the smoothing
    EE = np.concatenate((Energy,np.arange(pad+1)[1:]+Energy[-1]))
    Num = np.concatenate((NRSpec,np.zeros(pad)))
       
    ## Convolve the spectrum with an 'energy resolution'
    sigma_func = lambda x: x*np.sqrt((A/np.sqrt(x))**2+ (B/x)**2 + C**2) ## Energy Resolution Model
    NR_conv = variable_gaussian_convolve(EE,Num, sigma_func) # The convolution
    return NR_conv, EE

#%%

def MigScat_DD_mono_4c(NR_Energy_stepsize, EeThresh, lEeTh, NR_Energy_Thresh, NR_Energy_interpolation_stepsize, Eemin, Eemax,
                         NRType = 'C'):
    
    start_time = time.time()
    
    # Constants
    Energy_scaling = 1e6  # GeV <-> keV
    amu_to_GeV = 0.93149432  # amu to GeV/c^2
    sec_to_day = 86400  # seconds in a day
    Rate = 34  # [NR/s] total NR rate
    
    ## Establish variables based on NR-atom type
    if NRType == 'C':
        mass_Amu = 12.011  # [amu] average isotopic mass of carbon
        NR = 0.12 * Rate * sec_to_day  # [NR/day] C NR rate in CF4
        Quench = pd.read_csv(".\\Quenching\\CarbonQuench.csv")

    elif NRType == 'F':
        mass_Amu = 18.99840316 # [amu] average isotopic mass of fluorine
        NR = 0.879* Rate * sec_to_day # [NR/day] F NR rate in CF4
        Quench = pd.read_csv(".\\Quenching\\FlourineQuench.csv")

    else:
        print('NRType must be "C" or "F".')


    Mass = mass_Amu / amu_to_GeV  # [GeV/c^2] mass of atom type
    
    # Detection thresholds
    NR_Energy_Thresh = NR_Energy_Thresh / Energy_scaling  # Put the Recoil Energy Threshold into [GeV]
    
    Elec_Energy = np.arange(1.5, 20.01, 0.01)  # Electron Energy Interpolation Vector [keV]
    lEE = len(Elec_Energy)

    print(f"Calculating {NRType} dR/dE_R matrix...")
    
    # Load scattering cross-section data
    sDir = 'Scattering Cross-Sections/'
    NRsData = np.loadtxt(f'{sDir}{NRType}_spectrum_DD_v3.dat') ## Load in DD Spectrum for NRType
    
    NRsEnergy = NRsData.T[0] ## Cross Section Energies
    CrossSections = NRsData.T[1] ## Cross Sections
    
    NR_Energy_vec = NRsEnergy / Energy_scaling  # NR energy from GEANT4 simulation [GeV]
    NR_Energy_max = np.max(NR_Energy_vec)
    NR_Energy_span = np.arange(0, NR_Energy_max + NR_Energy_interpolation_stepsize, NR_Energy_interpolation_stepsize)  # Final ER span in [keV]
    
    dNdE_NR = PchipInterpolator(NR_Energy_vec, CrossSections)(NR_Energy_span) ## Interpolate the NR Spectrum to match NR_Energy
    dNdE_NR = (NR * dNdE_NR) / np.sum(dNdE_NR) ## Normalize it
    
    
    print(f"Calculated dR/dE_R matrix at {time.time() - start_time:.3f} s into run.")
    
    # Define kER
    NR_Energy_max_index = int((NR_Energy_max - NR_Energy_Thresh) / NR_Energy_stepsize + 1) ## Index of NR_Energy max
    # NR_Energy = np.arange(NR_Energy_Thresh, NR_Energy_max, NR_Energy_stepsize) * Energy_scaling  # Final NR_Energy span with Threshold [GeV]
    NR_Energy = np.linspace(NR_Energy_Thresh, NR_Energy_max, NR_Energy_max_index) * Energy_scaling # Final NR_Energy span with Threshold [GeV]
    lNRE = len(NR_Energy)
    
    Scattering_Rate = np.zeros(lNRE) ## Initialize Scattering_Rate 
    
    ## Sum over dR/dE_R
    for iE in range(NR_Energy_max_index):
        
        ERbinMin = (iE * NR_Energy_stepsize) + NR_Energy_Thresh ## Calculate lower ER bin edge
        ERbinMax = ((iE + 1) * NR_Energy_stepsize) + NR_Energy_Thresh ## Calculate upper ER bin edge
        maskErC = (NR_Energy_span > ERbinMin) & (NR_Energy_span < ERbinMax) ## get NR spectrum mask in bin
        masked_dRdER = dNdE_NR * maskErC ## x-section contributions in energy bin
        
        Scattering_Rate[iE] = np.sum(masked_dRdER) ## NR spectrum contribution in ER bin
    
    Scattering_Rate_cuml = np.cumsum(Scattering_Rate)    
    
    print(f"Calculated C dR/dE_R at {time.time() - start_time:.3f} s into run.")
    
    # Load ionization probability distributions
    pDir = 'Ionization Probabilities/'
    ProbData = np.loadtxt(f'{pDir}migdal_{NRType}_DHF_Lmax10_inclusive_v2.dat')
        
    NREnergy = (0.5 * Mass * 1e6) * ProbData[:, 1]**2  # v/c to non-rel KE [keV]
    elsampled = 30 # 30 electron energies sampled in Migdal ion probs
    rl3 = len(ProbData) // elsampled ## Reshaping factor
    
    rsProbData = ProbData[:, 2].reshape((elsampled, rl3)).T # Reshaped Mig ionisation probability
    rsEnergyData = NREnergy.reshape((elsampled, rl3)).T # reshaped NR kinetic energy
    rsElecEnergyData = ProbData[:, 0].reshape((elsampled, rl3)).T # Reshaped electron energy
    
    ## Initialize Interpolation
    ProbnkeV = np.zeros((lNRE, elsampled))
    ElecEnnkeV = np.zeros((lNRE, elsampled))
    EnergynkeV = np.zeros((lNRE, elsampled))
    
    ## Complete Interpolation in NR direction
    for i in range(elsampled):
        ProbnkeV[:, i]  = PchipInterpolator(rsEnergyData[:, i], rsProbData[:, i])(NR_Energy)
        ElecEnnkeV[:, i] = PchipInterpolator(rsEnergyData[:, i], rsElecEnergyData[:, i])(NR_Energy)
        EnergynkeV[:, i] = PchipInterpolator(rsEnergyData[:, i], rsEnergyData[:, i])(NR_Energy)

    ## Initialize Interpolation
    eProbnkeV = np.zeros((lNRE, lEE))
    eElecEnkeV = np.zeros((lNRE, lEE))

    ## Interpolate in the Ee direction
    for i in range(lNRE):
        eProbnkeV[i, :] = PchipInterpolator(ElecEnnkeV[i, :], ProbnkeV[i, :])(Elec_Energy)
        eElecEnkeV[i, :] = PchipInterpolator(ElecEnnkeV[i, :], ElecEnnkeV[i, :])(Elec_Energy)
    
    ## Initialize Ee Thresh Probability Vector
    Ee_Thresh_Probability_Vector = np.zeros((lNRE, lEeTh))
    
    for j in range(lEeTh): ## Loop over Ee Thresholds
        cedpdER = np.zeros((lNRE, lEE))
        for i in range(lEE):
            mask = eElecEnkeV[:, i] > EeThresh[j] ## Ee threshold mask
            cedpdER[:, i] = eProbnkeV[:, i] * mask ## Apply mask to probs
        for i in range(lNRE):
            ## Integrate in ER to get total prob at Ee Thresh's
            Ee_Thresh_Probability_Vector[i, j] = trapz(cedpdER[i, Elec_Energy > EeThresh[j]], Elec_Energy[Elec_Energy > EeThresh[j]])
    
    print(f"Calculated dP/dEe at {time.time() - start_time:.3f} s into run.")
    
    Probability_Spectrum = np.zeros((lEeTh, lNRE)) ## dRedER
    
    ## Completes the sum over dR/dE_R
    for ikER in range(NR_Energy_max_index):
        for ih in range(lEeTh): # Loop over Ee thresholds
            Probability_Spectrum[ih, ikER] = Scattering_Rate[ikER] * Ee_Thresh_Probability_Vector[ikER, ih] ## Probability Spectrum
    
    Probability_Spectrum_cuml = np.cumsum(Probability_Spectrum,axis = 1) ## Cumulative Probability Spectrum
    
    ## Apply quenching
    Scattering_Rate_quench = apply_quenching(Scattering_Rate, Quench)
    
    print(f"Sum of {NRType}: {sum(Scattering_Rate)} Sum of qC: {sum(Scattering_Rate_quench)}")
    
    ## Apply Resolution to NRs
    Scattering_Rate_quench_smear, NR_Energy = Apply_Resolution(NR_Energy,Scattering_Rate_quench)
    Scattering_Rate_quench_smear_cuml = np.cumsum(Scattering_Rate_quench_smear,axis = 0)
    
    ## Apply Resolution to ERs
    
    
    
    ## Add padding to the eProbability so that they can be mutliplied together to 
    padwidth = abs(eProbnkeV.T.shape[1] - len(Scattering_Rate_quench_smear))
    padding = np.zeros((eProbnkeV.T.shape[0],padwidth))
    eProbnkeV = np.concatenate((eProbnkeV,padding.T),axis = 0)
    
    
    
    ## Cross Multiply Them Together to get the heatmap
    Migdal_Rate_Heatmap = eProbnkeV.T * Scattering_Rate_quench_smear

    
    ## Final outputs
    Electron_Energy_Vector = eElecEnkeV[0, :] ## Ee vector
    Ee_Mask = (Electron_Energy_Vector >= Eemin) & (Electron_Energy_Vector <= Eemax) ## Ee energy cut mask
    Electron_Energy_Vector_cut = Electron_Energy_Vector[Ee_Mask] ## Apply Ee energy cuts
    Map = Migdal_Rate_Heatmap[Ee_Mask, :] ## Apply Ee cuts to Migdal Rate Map
    
    print(f"Total execution time: {time.time() - start_time:.3f} seconds.")
    # return NR_Energy, Scattering_Rate, Scattering_Rate_cuml, dRdE_RpCP, cdRdE_RpCP, M, pCEn
    return (NR_Energy, Scattering_Rate_quench_smear, Scattering_Rate_quench_smear_cuml,
            Probability_Spectrum, Probability_Spectrum_cuml, Map, Electron_Energy_Vector_cut)

#%%

def mig_scat_c6_dd_mono_4c(DkER, EeThresh, lEeTh, ERThresh, ERstepsize, Eemin, Eemax):
    import time
    start_time = time.time()
    
    # Constants
    ERscaling = 1e6  # GeV <-> keV
    amuToGeV = 0.93149432  # amu to GeV/c^2
    secToDay = 86400  # seconds in a day
    mCAmu = 12.011  # [amu] average isotopic mass of carbon
    R = 34  # [NR/s] total NR rate
    NR = 0.12 * R * secToDay  # [NR/day] C NR rate in CF4
    mC = mCAmu / amuToGeV  # [GeV/c^2] mass of carbon
    
    # Detection thresholds
    ERThresh = ERThresh / ERscaling  # [GeV]
    EeR = np.arange(1.5, 20.01, 0.01)  # [keV]
    lEeR = len(EeR)

    print("Calculating C dR/dE_R matrix...")
    
    # Load scattering cross-section data
    sDir = 'Scattering Cross-Sections/'
    NRsData = np.loadtxt(f'{sDir}C_spectrum_DD_v3.dat')
    NRsER = NRsData.T[0]
    dsdO = NRsData.T[1]
    
    ERvec = NRsER / ERscaling  # [GeV]
    ERmax = np.max(ERvec)
    ER = np.arange(0, ERmax + ERstepsize, ERstepsize)  # [keV]
    
    dNdER = PchipInterpolator(ERvec, dsdO)(ER)
    dRdER = NR * dNdER / np.sum(dNdER)
    
        
    print(f"Calculated C dR/dE_R matrix at {time.time() - start_time:.3f} s into run.")
    
    # Define kER
    kERmax = int((ERmax - ERThresh) / DkER + 1)
    kER = np.linspace(ERThresh, ERmax, kERmax) * ERscaling  # [keV]
    lkER = len(kER)
    
    dRdE_R = np.zeros(lkER)
    cdRdE_R = np.zeros(lkER)
    
    for ikER in range(kERmax):
        ERbinMin = ikER * DkER + ERThresh
        ERbinMax = (ikER + 1) * DkER + ERThresh
        
        maskErC = (ER > ERbinMin) & (ER < ERbinMax)
        masked_dRdER = dRdER * maskErC
        
        dRdE_R[ikER] = np.sum(masked_dRdER)
        cdRdE_R[:ikER + 1] += dRdE_R[ikER]
    
    print(f"Calculated C dR/dE_R at {time.time() - start_time:.3f} s into run.")
    
    # Load ionization probability distributions
    pDir = 'Ionization Probabilities/'
    CfData = np.loadtxt(f'{pDir}migdal_C_DHF_Lmax10_inclusive_v2.dat')
    pl3 = len(CfData) // 3
    CData = CfData#.reshape((pl3, 3))
    
    CNREnergy = 0.5 * mC * 1e6 * CData[:, 1]**2  # [keV]
    el3 = 30
    rl3 = len(CData) // el3
    
    rsCPData = CData[:, 2].reshape((el3, rl3)).T
    rsCEData = CNREnergy.reshape((el3, rl3)).T
    rsCeEData = CData[:, 0].reshape((el3, rl3)).T
    
    CPnkeV = np.zeros((lkER, el3))
    CeEnkeV = np.zeros((lkER, el3))
    CERkeV = np.zeros((lkER, el3))
    
    for i in range(el3):
        CPnkeV[:, i] = PchipInterpolator(rsCEData[:, i], rsCPData[:, i])(kER)
        CeEnkeV[:, i] = PchipInterpolator(rsCEData[:, i], rsCeEData[:, i])(kER)
        
    
    eCPnkeV = np.zeros((lkER, lEeR))
    eCeEnkeV = np.zeros((lkER, lEeR))

    for i in range(lkER):
        eCPnkeV[i, :] = PchipInterpolator(CeEnkeV[i, :], CPnkeV[i, :])(EeR)
        eCeEnkeV[i, :] = PchipInterpolator(CeEnkeV[i, :], CeEnkeV[i, :])(EeR)
    
    icedpdER = np.zeros((lkER, lEeTh))
    
    for j in range(lEeTh):
        cedpdER = np.zeros((lkER, lEeR))
        for i in range(lEeR):
            mask = eCeEnkeV[:, i] > EeThresh[j]
            cedpdER[:, i] = eCPnkeV[:, i] * mask
        for i in range(lkER):
            icedpdER[i, j] = trapz(cedpdER[i, EeR > EeThresh[j]], EeR[EeR > EeThresh[j]])
    
    print(f"Calculated dP/dEe at {time.time() - start_time:.3f} s into run.")
    
    dRdE_RpCP = np.zeros((lEeTh, lkER))
    cdRdE_RpCP = np.zeros((lEeTh, lkER))
    
    for ikER in range(kERmax):
        for ih in range(lEeTh):
            dRdE_RpCP[ih, ikER] = dRdE_R[ikER] * icedpdER[ikER, ih]
            cdRdE_RpCP[ih, :ikER + 1] += dRdE_RpCP[ih, ikER]
    
    # Apply quenching
    Cquench = pd.read_csv(".\\Quenching\\CarbonQuench.csv")
    qdRdE_R = apply_quenching(dRdE_R, Cquench)
    # qdRdE_R = dRdE_R # skip quenching
    
    ## Apply Resolution
    qrdRdE_R, kER = Apply_Resolution(kER,qdRdE_R, A = 1)
    qrdRdE_Rc = np.cumsum(qrdRdE_R)

    padwidth = abs(eCPnkeV.T.shape[1] - len(qrdRdE_R))
    padding = np.zeros((eCPnkeV.T.shape[0],padwidth))
    eCPnkeV = np.concatenate((eCPnkeV,padding.T),axis = 0)
    d2RdEedER = eCPnkeV.T * qrdRdE_R
    
    print(f"Sum of F: {sum(dRdE_R)} Sum of qF: {sum(qdRdE_R)}")
    
    # Final outputs
    CEn = eCeEnkeV[0, :]
    mCEn = (CEn >= Eemin) & (CEn <= Eemax)
    pCEn = CEn[mCEn]
    M = d2RdEedER[mCEn, :]
    
    
    print(f"Total execution time: {time.time() - start_time:.3f} seconds.")
    return kER, dRdE_R, cdRdE_R, dRdE_RpCP, cdRdE_RpCP, M, pCEn

def mig_scat_f6_dd_mono_4c(DkER, EeThresh, lEeTh, ERThresh, ERstepsize, Eemin, Eemax):
    import time
    start_time = time.time()
    
    # Constants
    ERscaling = 1e6  # GeV <-> keV
    amuToGeV = 0.93149432  # amu to GeV/c^2
    secToDay = 86400  # seconds in a day
    mCAmu = 12.011  # [amu] average isotopic mass of carbon
    R = 34  # [NR/s] total NR rate
    NR = 0.879 * R * secToDay  # [NR/day] C NR rate in CF4
    mC = mCAmu / amuToGeV  # [GeV/c^2] mass of carbon
    
    # Detection thresholds
    ERThresh = ERThresh / ERscaling  # [GeV]
    EeR = np.arange(1.5, 20.01, 0.01)  # [keV]
    lEeR = len(EeR)

    print("Calculating F dR/dE_R matrix...")
    
    # Load scattering cross-section data
    sDir = 'Scattering Cross-Sections/'
    NRsData = np.loadtxt(f'{sDir}F_spectrum_DD_v3.dat')
    NRsER = NRsData.T[0]
    dsdO = NRsData.T[1]
    
    ERvec = NRsER / ERscaling  # [GeV]
    ERmax = np.max(ERvec)
    ER = np.arange(0, ERmax + ERstepsize, ERstepsize)  # [keV]
    
    dNdER = PchipInterpolator(ERvec, dsdO)(ER)
    dRdER = NR * dNdER / np.sum(dNdER)
    
    print(f"Calculated F dR/dE_R matrix at {time.time() - start_time:.3f} s into run.")
    
    # Define kER
    kERmax = int((ERmax - ERThresh) / DkER + 1)
    kER = np.linspace(ERThresh, ERmax, kERmax) * ERscaling  # [keV]
    lkER = len(kER)
    
    dRdE_R = np.zeros(lkER)
    cdRdE_R = np.zeros(lkER)
    
    for ikER in range(kERmax):
        ERbinMin = ikER * DkER + ERThresh
        ERbinMax = (ikER + 1) * DkER + ERThresh
        
        maskErC = (ER > ERbinMin) & (ER < ERbinMax)
        masked_dRdER = dRdER * maskErC
        
        dRdE_R[ikER] = np.sum(masked_dRdER)
        cdRdE_R[:ikER + 1] += dRdE_R[ikER]
    
    print(f"Calculated F dR/dE_R at {time.time() - start_time:.3f} s into run.")
    
    # Load ionization probability distributions
    pDir = 'Ionization Probabilities/'
    CfData = np.loadtxt(f'{pDir}migdal_F_DHF_Lmax10_inclusive_v2.dat')
    pl3 = len(CfData) // 3
    CData = CfData#.reshape((pl3, 3))
    
    CNREnergy = 0.5 * mC * 1e6 * CData[:, 1]**2  # [keV]
    el3 = 30
    rl3 = len(CData) // el3
    
    rsCPData = CData[:, 2].reshape((el3, rl3)).T
    rsCEData = CNREnergy.reshape((el3, rl3)).T
    rsCeEData = CData[:, 0].reshape((el3, rl3)).T
    
    CPnkeV = np.zeros((lkER, el3))
    CeEnkeV = np.zeros((lkER, el3))
    CERkeV = np.zeros((lkER, el3))
    
    for i in range(el3):
        CPnkeV[:, i] = PchipInterpolator(rsCEData[:, i], rsCPData[:, i])(kER)
        CeEnkeV[:, i] = PchipInterpolator(rsCEData[:, i], rsCeEData[:, i])(kER)
        
    
    eCPnkeV = np.zeros((lkER, lEeR))
    eCeEnkeV = np.zeros((lkER, lEeR))
    
    for i in range(lkER):
        eCPnkeV[i, :] = PchipInterpolator(CeEnkeV[i, :], CPnkeV[i, :])(EeR)
        eCeEnkeV[i, :] = PchipInterpolator(CeEnkeV[i, :], CeEnkeV[i, :])(EeR)
    
    icedpdER = np.zeros((lkER, lEeTh))
    
    for j in range(lEeTh):
        cedpdER = np.zeros((lkER, lEeR))
        for i in range(lEeR):
            mask = eCeEnkeV[:, i] > EeThresh[j]
            cedpdER[:, i] = eCPnkeV[:, i] * mask
        for i in range(lkER):
            icedpdER[i, j] = trapz(cedpdER[i, EeR > EeThresh[j]], EeR[EeR > EeThresh[j]])
    
    print(f"Calculated dP/dEe at {time.time() - start_time:.3f} s into run.")
    
    dRdE_RpCP = np.zeros((lEeTh, lkER))
    cdRdE_RpCP = np.zeros((lEeTh, lkER))
    
    for ikER in range(kERmax):
        for ih in range(lEeTh):
            dRdE_RpCP[ih, ikER] = dRdE_R[ikER] * icedpdER[ikER, ih]
            cdRdE_RpCP[ih, :ikER + 1] += dRdE_RpCP[ih, ikER]
    
    # Apply quenching
    Cquench = pd.read_csv(".\\Quenching\\CarbonQuench.csv")
    qdRdE_R = apply_quenching(dRdE_R, Cquench)
    # qdRdE_R = dRdE_R # skip quenching
    
    ## Apply Resolution
    qrdRdE_R,kER = Apply_Resolution(kER,qdRdE_R, A = 1)
    qrdRdE_Rc = np.cumsum(qrdRdE_R)

    padwidth = abs(eCPnkeV.T.shape[1] - len(qrdRdE_R))
    padding = np.zeros((eCPnkeV.T.shape[0],padwidth))
    eCPnkeV = np.concatenate((eCPnkeV,padding.T),axis = 0)
    d2RdEedER = eCPnkeV.T * qrdRdE_R
    
    print(f"Sum of F: {sum(dRdE_R)} Sum of qF: {sum(qdRdE_R)}")
    
    # Final outputs
    CEn = eCeEnkeV[0, :]
    mCEn = (CEn >= Eemin) & (CEn <= Eemax)
    pCEn = CEn[mCEn]
    M = d2RdEedER[mCEn, :]
    
    print(f"Total execution time: {time.time() - start_time:.3f} seconds.")
    return kER, dRdE_R, cdRdE_R, dRdE_RpCP, cdRdE_RpCP, M, pCEn

