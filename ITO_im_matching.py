import numpy as np
import matplotlib.pyplot as plt
from daq_reader import DaqFile
from scipy.optimize import curve_fit
from itertools import chain
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hist import Hist
from tqdm import tqdm
import pymigdal as pm
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import glob
from skimage import io



def strip_to_pixel(strip_num):
    m = 2048 / 96
    return (strip_num * m - 12* m) + 100

def pixels_to_strips(pixels):
    s = 0
    if pixels <= 1024:
        s =  round((pixels+100)/21)
    elif pixels > 1024:
        s = round(((pixels+100)/21) - 59)
    return s

def pixel_len_to_ito_len(pixels):
    return round(pixels/21)

def chi_squared(ito, im, sig):
    return np.sum(((ito-im)/sig)**2)

def mask_event(mtiff, fnum, ds, dark):
    img = ds.images.from_mtiff_frame(mtiff, fnum) - dark
    frame = mtiff*200 + fnum
    for j, i in enumerate(ds.yolo[frame]):
        img[int(i.bbox[1]):int(i.bbox[3]), int(i.bbox[0]):int(i.bbox[2])] = np.nan
        if j == 0:
            img[:int(i.bbox[1])] = np.nan
            img[int(i.bbox[3]):] = np.nan
    return img


    
import matplotlib.pyplot as pl
import scipy.interpolate as interp

def normalise_plot(mtiff, fnum,ds,dark):
    '''
    This plots an image with its corresponding ITO
    
    It may be very crucial to change the energy scaling for im and it.
    ITO scale factors can be found at: /mercury/data2/lkm/Fe55_summary.csv ### ~~~ LEX

    '''
    
    frame = mtiff * 200 + fnum
    
    fig, axes = plt.subplots(nrows=3, figsize=(9,14))
#     fifi,axi = plt.subplots()
#     axii = axi.twinx()
    fii,aii = plt.subplots()
    axes[1].sharex(axes[0])
    
    axes[1].imshow((ds.images.from_mtiff_frame(mtiff, fnum) - dark), norm=LogNorm(vmin=1),cmap='jet', aspect="auto",origin='lower')
    axes[1].set_xlabel("x pixel")
    axes[1].set_ylabel("y pixel")
    ito_events = np.concatenate((ds.frame_to_daq.get(frame-1, []),ds.frame_to_daq.get(frame, []),ds.frame_to_daq.get(frame+1, [])))
    print(ito_events)
    def bounding_box(xx):
        xmin, ymin, xmax, ymax = xx
        box = Rectangle((xmin, ymin), xmax - xmin, ymax - ymin)
        box.set(fill=None, color="red")
        return box
    
    img = ds.images.from_mtiff_frame(mtiff, fnum) - dark
    axes[0].set_xlim(0,2048)
    
    ito_fits = []
    ito_nums = [] 
    chi_sqrs_sp = []
    chi_sqrs_in = []
    for m, i in enumerate(ds.yolo[frame]):
        if m == 0:
            im_bb = img[int(i.bbox[1]):int(i.bbox[3]),int(i.bbox[0]):int(i.bbox[2])].sum(axis=0)
            axes[1].add_artist(bounding_box(i.bbox))    
            binning = np.linspace(i.bbox[0], i.bbox[2],pixel_len_to_ito_len(len(im_bb)))
            bins = [int(b) for b in binning]
            im_x1, im_x2 = bins[0], bins[-1]
            
            axes[1].vlines(im_x1, 0,1152, color='r', linestyle=':')
            axes[1].vlines(im_x2, 0,1152, color='r', linestyle=':')
            
            if im_x1 < 1024:
                axes[2].vlines(pixels_to_strips(im_x1), 0,500, color='r', linestyle=':',zorder=9)
            else:
                axes[2].vlines(pixels_to_strips(im_x1)+59, 0,500, color='r', linestyle=':',zorder=9)
            if im_x2 < 1024:
                axes[2].vlines(pixels_to_strips(im_x2), 0,500, color='r', linestyle=':',zorder=9)
            else:
                axes[2].vlines(pixels_to_strips(im_x2)+59, 0,500, color='r', linestyle=':',zorder=9)
                   
                
            
            bins = [b - bins[0] for b in bins]
            im_bb = (im_bb/29.985596) * 0.25325724/3
            
            axes[0].stairs(im_bb[bins[:-1]], binning, label='image', color='k',linewidth = 5)
            im_fit = im_bb[bins[:-1]]
            im_pk = np.argmax(im_fit)
            im_e = np.sum(im_fit)
#             axii.hlines(im_e,0,len(ito_events))
#             print(im_e)

            
    masked = mask_event(mtiff, fnum)
    
    mask_sum = np.nansum(masked, axis=0)
    mask_sum = (mask_sum/29.985596) * 0.25325724/3
    im_err = np.std(mask_sum)/np.sqrt(len(mask_sum))
    
    colors = pl.cm.rainbow(np.linspace(0,1,len(ito_events)))
    
    for k, daq_num in enumerate(ito_events):
        event = ds.daq[daq_num, :65, :480][1].squeeze()
        baseline = event[:, :100].mean(axis=-1, keepdims=True)
        event = event - baseline
        event= event[:60, :]
        energy = event[pixels_to_strips(im_x1): pixels_to_strips(im_x2), 200:350].sum() * 2*5.9/1.1

        axii.scatter(k,energy)
        if (energy > im_e/2):# and energy < im_e*4):#im_e/4):# and energy < im_e*2):
            itfit = event.sum(axis=-1)*2*5.9/1.1
            axes[0].stairs(np.tile(itfit, 2), strip_to_pixel(np.arange(121)), label=f'ITO {k}',color=colors[k])
            ito_fits.append(itfit)
            ito_nums.append(k)
            
    axes[0].set_title(f'MTIFF = {mtiff}, frame = {fnum}')
    axes[0].legend(frameon=False, bbox_to_anchor=(0.7,0.5,0.5,0.5))#, loc='upper left')
    axes[0].set_ylabel("Energy [keVee]")
    for n, ito in enumerate(ito_fits):
        ndf = len(ito[pixels_to_strips(im_x1)+1: pixels_to_strips(im_x2)-1])

        maskit = np.concatenate((ito[:pixels_to_strips(im_x1)-3],ito[pixels_to_strips(im_x2)+3:]))
        
        ito_err = np.subtract(*np.percentile(maskit, [75, 25]))/np.sqrt(len(maskit))*2*5.9/1.1
        sig = np.sqrt(im_err**2 + ito_err**2) 
        
        ## Interpolate to make sure that the snippits we're doing chi-squared on match size ##
        
        if pixels_to_strips(im_x1) > pixels_to_strips(im_x2):
            it_fit = np.concatenate((ito_fits[n][pixels_to_strips(im_x1):60],ito_fits[n][:pixels_to_strips(im_x2)]))
        else:
            it_fit = ito_fits[n][pixels_to_strips(im_x1):pixels_to_strips(im_x2)]
        
        
        tfit_interp = interp.interp1d(np.arange(it_fit.size),it_fit)
        itfit_resize = itfit_interp(np.linspace(0,it_fit.size-1,im_fit.size))
        
        
        chisq = chi_squared(itfit_resize, im_fit, sig)/(ndf-1)


        chi2 = chi_squared(np.sum(ito_fits[n][pixels_to_strips(im_x1)-1: pixels_to_strips(im_x2)+1]), np.sum(im_fit),sig)
#         aii.plot(ito_fits[n][pixels_to_strips(im_x1)-1: pixels_to_strips(im_x2)+1],color=colors[ito_nums[n]])
        axes[0].text(0.3, (n/2+0.2)*0.2 ,f' $\chi^2 / NDF$ {ito_nums[n]} = {chisq:.1f}, {chi2:.1f}', transform = axes[0].transAxes)
        
        chi_sqrs_in.append(chi2)
        chi_sqrs_sp.append(chisq)
    
    chi_sqrs = np.sqrt(np.array(chi_sqrs_in)**2+3*np.array(chi_sqrs_sp)**2)
    print([i for i in zip(ito_nums, chi_sqrs)])
#     axi.scatter(ito_nums,chi_sqrs,marker = 'x')


    try:
        chosenone = np.argmin(chi_sqrs)
    except:
        print("Track Was Not Found In ITO.")
    
    axes[0].stairs(np.tile(ito_fits[chosenone], 2), s)
    
    
def it_im_match(mtiff,fnum):
    
        
    '''
    It may be very crucial to change the energy scaling for im and it.
    ITO scale factors can be found at: /mercury/data2/lkm/Fe55_summary.csv ### ~~~ LEX
    
    This also doesn't seem to work for edge cases, probably because no flat fielding is done.
    
    This function returns the ito index and corresponding chi-square fit (sort of chi-squared)
    '''
    
    frame = mtiff * 200 + fnum
    ito_events = np.concatenate((ds.frame_to_daq.get(frame-1, []),ds.frame_to_daq.get(frame, []),ds.frame_to_daq.get(frame+1, [])))

    img = ds.images.from_mtiff_frame(mtiff, fnum) - dark
    
    ito_fits = []
    ito_nums = [] 
    chi_sqrs_sp = []
    chi_sqrs_in = []
    for m, i in enumerate(ds.yolo[frame]):
        if m == 0:
            im_bb = img[int(i.bbox[1]):int(i.bbox[3]),int(i.bbox[0]):int(i.bbox[2])].sum(axis=0)
            binning = np.linspace(i.bbox[0], i.bbox[2],pixel_len_to_ito_len(len(im_bb)))
            bins = [int(b) for b in binning]
            im_x1, im_x2 = bins[0], bins[-1]
            
            bins = [b - bins[0] for b in bins]
            im_bb = (im_bb/29.985596) * 0.25325724/3
            
            im_fit = im_bb[bins[:-1]]
            im_pk = np.argmax(im_fit)
            im_e = np.sum(im_fit)
            
    masked = mask_event(mtiff, fnum)
    
    mask_sum = np.nansum(masked, axis=0)
    mask_sum = (mask_sum/29.985596) * 0.25325724/3
    im_err = np.std(mask_sum)/np.sqrt(len(mask_sum))
        
    for k, daq_num in enumerate(ito_events):
        event = ds.daq[daq_num, :65, :480][1].squeeze()
        baseline = event[:, :100].mean(axis=-1, keepdims=True)
        event = event - baseline
        event= event[:60, :]
        energy = event[pixels_to_strips(im_x1): pixels_to_strips(im_x2), 200:350].sum() * 2*5.9/1.1

        if (energy > im_e/2):# and energy < im_e*4):#im_e/4):# and energy < im_e*2):
            itfit = event.sum(axis=-1)*2*5.9/1.1
            ito_fits.append(itfit)
            ito_nums.append(k)
            
    for n, ito in enumerate(ito_fits):
        ndf = len(ito[pixels_to_strips(im_x1)+1: pixels_to_strips(im_x2)-1])
        maskit = np.concatenate((ito[:pixels_to_strips(im_x1)-3],ito[pixels_to_strips(im_x2)+3:]))

#         ito_err = np.std(maskit)/np.sqrt(len(maskit))*2*5.9/1.1
#         ito_err = ito_err/np.sum(ito)       
        ito_err = np.subtract(*np.percentile(maskit, [75, 25]))/np.sqrt(len(maskit))*2*5.9/1.1
        sig = np.sqrt(im_err**2 + ito_err**2) 
        
        ## Interpolate to make sure that the snippits we're doing chi-squared on match size ##
        
        
        if pixels_to_strips(im_x1) > pixels_to_strips(im_x2):
            it_fit = np.concatenate((ito_fits[n][pixels_to_strips(im_x1):60],ito_fits[n][:pixels_to_strips(im_x2)]))
        else:
            it_fit = ito_fits[n][pixels_to_strips(im_x1):pixels_to_strips(im_x2)]
        
        itfit_interp = interp.interp1d(np.arange(it_fit.size),it_fit)
        itfit_resize = itfit_interp(np.linspace(0,it_fit.size-1,im_fit.size))
        
        
        chisq = chi_squared(itfit_resize, im_fit, sig)/(ndf-1)
        chi2 = chi_squared(np.sum(ito_fits[n][pixels_to_strips(im_x1)-1: pixels_to_strips(im_x2)+1]), np.sum(im_fit),sig)
        
        chi_sqrs_in.append(chi2)
        chi_sqrs_sp.append(chisq)
    
    chi_sqrs = np.sqrt(np.array(chi_sqrs_in)**2+3*np.array(chi_sqrs_sp)**2)

    try:
        chosenone = np.argmin(chi_sqrs)
        return ito_events[ito_nums[chosenone]], chi_sqrs[chosenone]  
        
    except:
        return np.nan, np.nan