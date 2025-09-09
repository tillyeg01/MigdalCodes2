# -*- coding: utf-8 -*-
"""
Created on Mon Feb  3 15:47:29 2025

@author: tilly
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit as cf
import pandas as pd
from scipy.interpolate import splev, splrep, CubicSpline
import StudyFunctionSheet as FS
import time

#### Preliminary Investigating ####
plt.close('all')

filedir = '/mercury/data3/tillyeg01/Energy_Scaling_Data/'

# Load and process quenching data
Fquench = pd.read_csv(f"{filedir}/Quenching/FlourineQuench.csv")#, header=1, names=["Energy", "Quench"])
Cquench = pd.read_csv(f"{filedir}/Quenching/CarbonQuench.csv")#, header=1)#, names=["Energy", "Quench"])

# Interpolation of quenching data
CEs = np.arange(Cquench['x'].iloc[0], Cquench['x'].iloc[-1])
FEs = np.arange(Fquench['x'].iloc[0], Fquench['x'].iloc[-1])

# Es = np.arange(0, 721)
qF = 0.7
qC = 0.7
FQspline = splev(FEs, splrep(Fquench["x"], Fquench["x"]*qF))
CQspline = splev(CEs, splrep(Cquench["x"], Cquench["x"]*qC))

FQfitpars, FQcov = cf(FS.LindhardFormula,Fquench["x"], Fquench[" y"]*qF)#,bounds=(0,np.inf))
CQfitpars, FQcov = cf(FS.LindhardFormula,Cquench["x"], Cquench[" y"]*qC)#,bounds=(0,np.inf))

# FQfit = FS.LindhardFormula(FEs,*FQfitpars)
# CQfit = FS.LindhardFormula(CEs,*CQfitpars)

# Visualization of quenching factors
fig,(ax,a2) = plt.subplots(2,1, figsize=(15,9.5))
# ax.plot(Fquench["Energy"], Fquench["Quench"], 'o', label="Fluorine Data")
# ax.plot(Cquench["Energy"], Cquench["Quench"], 'o', label="Carbon Data")
ax.plot(FEs, FQspline, '-', label="Fluorine Spline")
ax.plot(CEs, CQspline, '-', label="Carbon Spline")
ax.vlines(710,0,1.2,linestyle = '--',color='k',label = 'Carbon Endpoint')
ax.hlines(splev(710, splrep(Cquench["x"], Cquench[" y"]*qC)),1,3E3,linestyle = '--',color='k')

ax.vlines(475,0,1.2,linestyle = '--',color='slategray',label = 'Flourine Endpoint')
ax.hlines(splev(475, splrep(Fquench["x"], Fquench[" y"]*qF)),1,3E3,linestyle = '--',color='slategray')


ax.hlines(1,1,3E3,linestyle = '-',color='k')

# ax.plot(FEs, FQfit, '-', label="Fluorine Fit")
# ax.plot(CEs, CQfit, '-', label="Carbon Fit")

# a2.plot(FEs, (FQfit - FQspline)/FQspline,label = 'flourine')
# a2.plot(CEs, (CQfit - CQspline)/CQspline,label = 'carbon')

ax.set(xscale = "log", title = "Quenching Factors", 
       xlabel = "Energy [keV]", ylabel = "Quenching Factor",
       ylim = [0,1.2], xlim = [3,3E3])
a2.set(xscale = "log", 
       xlabel = "Energy [keV]", ylabel = "\% difference spline vs fit")
ax.legend()
# a2.legend()
ax.grid(True, which='both',color='lightslategray',linestyle = ':',alpha = 0.6)
# a2.grid(True)
plt.show()

#%%


# plt.close('all')
sDir = f'{filedir}Scattering_Cross_Sections/'
NRsData1C = np.loadtxt(f'{sDir}C_spectrum_DD_v3.dat')
NRsData2C = np.loadtxt(f'{sDir}C_spectrum_DD_v4.dat')

fig,(ax,ax2, ax3) = plt.subplots(1,3)
ax.plot(NRsData1C.T[0],NRsData1C.T[1],label = 'Tims C Spectrum')
ax.plot(NRsData2C.T[0],NRsData2C.T[1],label = 'Tims Fid C Spectrum')
ax.set(yscale='log',xlabel = 'E [keVr]', ylabel = 'Fraction [1/keVr]', title = 'Carbon')
ax.legend()
ax.grid(which='both')


a1 = ax.twinx()
a1.plot(NRsData2C.T[0],(NRsData2C.T[1]/NRsData1C.T[1]))#/Num)


NRsData1F = np.loadtxt(f'{sDir}F_spectrum_DD_v3.dat')
NRsData2F = np.loadtxt(f'{sDir}F_spectrum_DD_v4.dat')
ax2.plot(NRsData1F.T[0],NRsData1F.T[1],label = 'Tims F Spectrum')
ax2.plot(NRsData2F.T[0],NRsData2F.T[1],label = 'Tims Fid F Spectrum')
ax2.set(yscale='log',xlabel = 'E [keVr]', ylabel = 'Fraction [1/keVr]', title = 'Flourine')
ax2.legend()
ax2.grid(which='both')

a2 = ax2.twinx()
a2.plot(NRsData2F.T[0],(NRsData2F.T[1]/NRsData1F.T[1]))#/Num)


EEi = NRsData1C.T[0]
CNum= NRsData1C.T[1]
FNum= NRsData1F.T[1]*7.33 
Cpad = 100
Fpad = (len(CNum)+Cpad) - len(FNum)
EEi = np.concatenate((EEi,np.arange(Cpad+1)[1:]*5+EEi[-1]))
CNum = np.concatenate((CNum,np.zeros(Cpad)))
FNum = np.concatenate((FNum,np.zeros(Fpad)))
Num = CNum+FNum



CNum1= NRsData2C.T[1]
FNum1= NRsData2F.T[1]*8.05## 7.33 for no fiducial
Cpad1 = 100
Fpad1 = (len(CNum1)+Cpad1) - len(FNum1)
CNum1 = np.concatenate((CNum1,np.zeros(Cpad1)))
FNum1 = np.concatenate((FNum1,np.zeros(Fpad1)))
Num1 = CNum1+FNum1

ax3.plot(EEi,Num,label = 'Tims Spectrum')
ax3.plot(EEi,Num1,label = 'Tims Fid Spectrum')
ax3.set(yscale='log',xlabel = 'E [keVr]', ylabel = 'Fraction [1/keVr]', title = 'Total')
ax3.grid(which='both')
ax3.legend()

# a3 = ax3.twinx()
# a3.plot(EEi,(Num1/Num))#/Num)
# a3.set(ylabel = '(Fid/Raw)')#'/Raw')

plt.show()
print('C',np.max(NRsData2C.T[0]),'F',np.max(NRsData2F.T[0]))
print('Tim: C',np.sum(NRsData2C.T[1]),'F',np.sum(NRsData2F.T[1]))
print('Alex: C',np.sum(NRsData1C.T[1]),'F',np.sum(NRsData1F.T[1]))

#%% Variable Gaussian Convolution
# plt.close('all')

EEi = NRsData2C.T[0]
CNum= NRsData2C.T[1]
FNum= NRsData2F.T[1]*8.05## 7.33 for no fiducial


TimQNRsDataC = np.loadtxt(f'{sDir}C_spectrum_DD_v3_q.dat')
TimQNRsDataF = np.loadtxt(f'{sDir}F_spectrum_DD_v3_q.dat')

print('carbon')
st1 = time.time()
qCNum = FS.apply_quenching(CNum, Cquench, dE = np.mean(np.diff(EEi)), TC = TimQNRsDataC, show = False)
print(f'Quenching took {time.time() - st1} seconds')
print('flourine')
st = time.time()
qFNum = FS.apply_quenching(FNum, Fquench, dE = np.mean(np.diff(EEi)), TC = TimQNRsDataF, show = False)
print(f'Quenching took {time.time() - st} seconds')

EE = np.arange(len(qCNum))+1
# pause
# qCNum = CNum
# qFNum = FNum

Cpad = 100
Fpad = (len(CNum)+Cpad) - len(FNum)
EEi = np.concatenate((EEi,np.arange(Cpad+1)[1:]*5+EEi[-1]))
CNum = np.concatenate((CNum,np.zeros(Cpad)))
FNum = np.concatenate((FNum,np.zeros(Fpad)))
Num = CNum+FNum

E1 = 100
E2 = 200

E1ind = np.where(EEi >= E1)[0][0]
E2ind = np.where(EEi >= E2)[0][0]

Num = Num/(np.sum(Num[E1ind:E2ind])*np.diff(EEi)[2])


qCpad = 100
qFpad = (len(qCNum)+qCpad) - len(qFNum)
EE = np.concatenate((EE,np.arange(qCpad+1)[1:]+EE[-1]))
qCNum = np.concatenate((qCNum,np.zeros(qCpad)))
qFNum = np.concatenate((qFNum,np.zeros(qFpad)))
qNum = qCNum+qFNum
qNum = qNum/(np.sum(qNum[E1:E2])*np.diff(EE)[2])

# qNum = Num
# fig,ax = plt.subplots(2,1, figsize = (15,9.5))
# ax[0].plot(EEi,CNum,'.')
# ax[0].plot(EE,qCNum,'.')
# ax[0].set(yscale = 'log')

# ax[1].plot(EEi,FNum,'.')
# ax[1].plot(EE,qFNum,'.')
# ax[1].set(yscale = 'log')




a = 1#125#0.125#125#0.304 ## Determined by Jeff's spectrum
b = 0.8
c = 0.1

# a = 0.125
# b = 0.8
# c = 0.1
scale = 1.25

## Convolve the spectrum with an 'energy resolution'
sigma_func = lambda x: x*np.sqrt((a/np.sqrt(x))**2+ (b/x)**2 + c**2)
# Num_conv = FS.variable_gaussian_convolve(EE,qNum, sigma_func)
st = time.time()
Num_conv,EE1 = FS.Apply_Resolution(EE, qNum, a,b,c)
print(f'Resolution Convolution took {time.time() - st} seconds')
print(f'Total process took {time.time() - st1} seconds')

## Add an energy scaling factor (for missing light in Fe-55)
Num_conv2 = Num_conv/(np.sum(Num_conv[int(E1/scale):int(E2/scale)])*(scale*np.diff(EE1)[2]))
Num_conv2spline = CubicSpline(EE1*scale,Num_conv2) ## x = Energy, y = Quenching Factor
Num_conv2 = Num_conv2spline(EE1)

## Suppress higher energy tracks due to fiducialisation
# Num_conv3 = (-2.5E-6*(EE1*scale)+0.00204)*Num_conv2
# Num_conv3 = Num_conv3/(np.sum(Num_conv3[int(E1/scale):int(E2/scale)])*(scale*np.diff(EE1)[2]))

fig,(ax,a2) = plt.subplots(2,1,gridspec_kw={'height_ratios': [3, 1]},figsize=(15,9.55),sharex=True) #15,9.5
ax.plot(EEi,Num,color='steelblue',linestyle = '--',label = 'Tims GEANT4 Spectrum')
ax.plot(EE,qNum,color='mediumorchid',linestyle = '--', label = 'Quenched Spectrum')
# ax.plot(EE1,Num_conv,color='coral',linestyle = ':',linewidth = 2, label = 'Resolution Convolved Spectrum')
ax.plot(EE1,Num_conv2,color='coral',linewidth = 2, label = f'Resolution Convolved Spectrum scaling by {scale}')

# ax.plot(EE1*scale,Num_conv3,color='magenta',linewidth = 2, label = f'Resolution Convolved Spectrum scaling by {scale}')

## Check endpoints
# ax.vlines(710, 0.0000001,1,color='red', linestyle = '--')
# ax.vlines(710*splev(710, splrep(Cquench["x"], Cquench[" y"])), 0.0000001,1,color='red', linestyle = '--')
# ax.vlines(475, 0.0000001,1,color='magenta', linestyle = '--')
# ax.vlines(475*splev(475, splrep(Fquench["x"], Fquench[" y"])), 0.0000001,1,color='magenta', linestyle = '--')



# ax.vlines(E1, 0.0000001,1,color='green', linestyle = '--')
# ax.vlines(E2, 0.0000001,1,color='green', linestyle = '--')

ax.fill_betweenx(np.linspace(1E-7,1,100),E1,E2,color='green',alpha = 0.2)
ax.text(E1*1.05,1.1E-4,'Normalisation\nRegion',color = 'green')
fig.suptitle(fr'A:{a}, B:{b}, C:{c}')
# pause

Jeff_Bins_allE_i_o = np.load(f'{filedir}Jeff_Spectra/original_energies_all_bin_boundaries.npy')[1:]
Jeff_Bins_allE_o = (Jeff_Bins_allE_i_o[:-1] + Jeff_Bins_allE_i_o[1:])/2
Jeff_Counts_allE_o = np.load(f'{filedir}Jeff_Spectra/original_energies_all_bin_counts.npy')[1:]

E1ind_o = np.where(Jeff_Bins_allE_o >= E1)[0][0]
E2ind_o = np.where(Jeff_Bins_allE_o >= E2)[0][0]
Jeff_Counts_allE_o = Jeff_Counts_allE_o/(np.sum(Jeff_Counts_allE_o[E1ind_o:E2ind_o])*(np.diff(Jeff_Bins_allE_o)[2]))
ax.plot(Jeff_Bins_allE_o,Jeff_Counts_allE_o, ':', color = 'k', label = 'Jeffs Original Measured Spectrum')





Jeff_Bins_allE_i = np.load(f'{filedir}Jeff_Spectra/improved_energies_all_bin_boundaries.npy')[1:]
Jeff_Bins_allE = (Jeff_Bins_allE_i[:-1] + Jeff_Bins_allE_i[1:])/2
Jeff_Counts_allE = np.load(f'{filedir}Jeff_Spectra/improved_energies_all_bin_counts.npy')[1:]

E1ind = np.where(Jeff_Bins_allE >= E1)[0][0]
E2ind = np.where(Jeff_Bins_allE >= E2)[0][0]
Jeff_Counts_allE = Jeff_Counts_allE/(np.sum(Jeff_Counts_allE[E1ind:E2ind])*(np.diff(Jeff_Bins_allE)[2]))
ax.plot(Jeff_Bins_allE,Jeff_Counts_allE, '-', color = 'k', label = 'Jeffs Improved Measured Spectrum')
# ax.plot(Jeff_Bins_allE,Num_conv2spline(Jeff_Bins_allE),color='coral',linewidth = 2, label = f'Resolution Convolved Spectrum scaling by {scale}')

ax.legend()
ax.set(xlabel = '$E_{NR}$ (keV)', ylabel = 'Fraction',
        yscale = 'log', 
       ylim = [1E-4,np.max(Jeff_Counts_allE)],
       xlim = [0,1000]
       )
ax.grid(True,which = 'both')

Num_conv2i = Num_conv2spline(Jeff_Bins_allE)

Resid = (Num_conv2i-Jeff_Counts_allE)/Jeff_Counts_allE
a2.plot(Jeff_Bins_allE, Resid*100, color = 'k')
a2.hlines(0,0,1000, color = 'k', linestyle = '--')
a2.hlines(-100,0,1000, color = 'k', linestyle = '--')
a2.hlines(100,0,1000, color = 'k', linestyle = '--')

a2.set(xlabel = '$E_{NR}$ (keV)', ylabel = 'Residuals (%)',
        # yscale = 'log', 
       # ylim = [1E-4,np.max(Jeff_Counts_allE)]
       )
a2.locator_params(axis='y', nbins=10) 

a2.grid(True,which = 'both')

fig.tight_layout()
plt.show()