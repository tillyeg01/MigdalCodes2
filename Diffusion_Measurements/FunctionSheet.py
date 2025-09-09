### Track Width/Length Functions ###
import numpy as np


def raw_moment(data, i_order, j_order):
    nrows, ncols = data.shape
    y_indices, x_indicies = np.mgrid[:nrows, :ncols]
    return (data * x_indicies**i_order * y_indices**j_order).sum()

def moments_cov(data):
    data_sum = data.sum()
    m10 = raw_moment(data, 1, 0)
    m01 = raw_moment(data, 0, 1)
    x_centroid = m10 / data_sum
    y_centroid = m01 / data_sum
    u11 = (raw_moment(data, 1, 1) - x_centroid * m01) / data_sum
    u20 = (raw_moment(data, 2, 0) - x_centroid * m10) / data_sum
    u02 = (raw_moment(data, 0, 2) - y_centroid * m01) / data_sum
    cov = np.array([[u20, u11], [u11, u02]])
    return cov

def lengths(img):
    img = np.nan_to_num(img,posinf=0,neginf=0)
    cov = moments_cov(img)
    evals, evecs = np.linalg.eig(cov)
    return evals,evecs


def binim(image,n=(21.33,21.33)):
    """Bin Image by n"""
    if n == 0:
        return image
    else:
        b = image.shape[0]//n[0]
        a = image.shape[1]//n[1]
#         image_bin = image.reshape(-1, n, b, a).sum((0,1)) / n
        try:
            image_bin = image.reshape(b,n[0],a,n[1]).mean(3).mean(1)
        except Exception as e:
            print(e)
            print("Acceptable bins are 1, 2, 4, 8, 16, 32, 64, 128")

        return image_bin


##length= lengths(im)[0][0]
##width= lengths(im)[0][1] ??? Check

def ITO_upscale(event):
    ''' Make sure the vertical axis represents time'''
    scalefact = (2048/4/8.1)*(10/120)  
    up_event = np.repeat(event,scalefact,axis=1) ##new camera?

    return up_event

def BL_Sub(event,llim = 1, ulim = 100):
    for i,V in enumerate(event):
        mean = np.mean(event[i][llim:ulim])
        event[i]=event[i]-mean
    return event
    
    
import sys
sys.path.append('/home/ppd/tillyeg01/MigdalCodes/MIGDAL3dreconstruction/')
# sys.path.append('/mercury/data2/tilly/MigdalCodes/MIGDAL3dreconstruction/')

import RFFunctions as RF
class Track:
    def __init__(self,xs,ys,Is,im):
        '''
        Class for containing track information

        Parameters
        ----------
        xs : array
            Array of track x-coordinates
        ys : array
            Array of track y-coordinates
        Is : array
            Array of pixel intensities
        im : 2D array 
            Image containing the track

        '''
        self.xs = xs
        self.ys = ys
        self.Is = Is
        self.total_I = np.sum(self.Is)
        
        minx,miny = np.min(xs),np.min(ys)
        maxx,maxy = np.max(xs),np.max(ys)
        
        self.im = im[int(miny-2):int(maxy+3),
                     int(minx-2):int(maxx+3)]
        self.im_origin = np.array([int(minx-2), int(miny-2)])
        self.weighted_center = np.array([np.sum(self.Is * self.xs)/self.total_I,
                                         np.sum(self.Is * self.ys)/self.total_I])
        self.center = np.array([np.mean(self.xs), np.mean(self.ys)])
        self.density = self.total_I / len(self.xs)
        self.I_Std = np.std(self.Is)
        self.CDiff = np.linalg.norm(self.center-self.weighted_center)
        self.length= lengths(self.im)[0][0]
        
    def __str__(self):
        x,y = self.get_weighted_centre()
        return f'X: {x:.2f}, Y: {y:.2f}, I: {self.total_I:.2f}'
    
    def get_centre(self):
        return np.array([np.mean(self.xs), np.mean(self.ys)])
    
    def get_weighted_centre(self):
        return np.array([np.sum(self.Is * self.xs)/self.total_I,
                         np.sum(self.Is * self.ys)/self.total_I])
    
    

def tracks_in_im(im, filt_im, noise, threshold): #****************************************

    y,x = np.where(filt_im >= threshold)
    yx = np.stack([y,x],axis=-1)

    try:
        labels = sklc.DBSCAN(eps=3,min_samples=5).fit_predict(yx, sample_weight = filt_im[y,x])
        track_labels = list(set(labels))
        num_tracks = len(track_labels)

        for i in range(num_tracks):
            lab = track_labels[i]
            if lab < 0: # noise label
                continue
            else:
                locs = np.where(labels==lab)[0]
                if len(locs)>30:
                    x_ = x[locs]
                    y_ = y[locs]

                    if np.min(x_)-2 <= 0 or np.min(y_)-2 <= 0 or np.max(x_)+3 >= im.shape[1] or np.max(y_)+3 >= im.shape[0]:
                        yield None
                    else:
                        Is = im[y_,x_] * noise[y_,x_]
                        pk = np.argmax(Is)

                        r = 25

                        dists = np.sqrt((x_-x_[pk])**2+(y_-y_[pk])**2)
                        newx = x_[dists < r]
                        newy = y_[dists < r]
                        newI = Is[dists < r]

                        ax.scatter(newx,newy,alpha = 0.5,s = 1,c = 'w')
                        threshs = np.linspace(0,500,20)
                #         xts = [t.xs[np.where(t.Is > i)[0]] for i in threshs]
                #         yts = [t.ys[np.where(t.Is > i)[0]] for i in threshs]
                #         its = [t.Is[np.where(t.Is > i)[0]] for i in threshs]
                        xts = [newx[np.where(newI > i)[0]] for i in threshs]
                        yts = [newy[np.where(newI > i)[0]] for i in threshs]
                        its = [newI[np.where(newI > i)[0]] for i in threshs]
                        
                        yield Track(newx,newy,newI,im)
                else:
                    yield None


    except Exception as e:
#         print(e)
#         print("Error with DBSCAN algorithm or fit with image, perhaps there are no tracks here.")
        yield None        





def get_ridge(img,sigma, lthresh, uthresh, minlen, linkthresh, logim = False):
    '''
    Create a figure containing the image of the particle track and its
    ridgeline. Two plots are produced in this figure. One is in linear space
    and the other is in log space. On both, the unlinked and linked ridges are
    plotted. The linked are plotted as a thin white line overlayed on the 
    colored points of the unlinked lines.
    
    Parameters
    ----------
    img: numpy array
        The image for analysis.
    sigma : float
        Sigma for derivative determination (somehow relate to track width).
    lthresh : float
        Lower threshold for the ridgefinding algorithm.
        This excludes tracks whose hessian eigenvalues fall below lthresh.
    uthresh : float
        Upper threshold for the ridgefinding algorithm.
        This excludes tracks whose hessian eigenvalues exceed uthresh.
    minlen : int
        Minimum track length accepted.
    linkthresh : int
        The maximum distance between endpoints allowed for linking ridges.
        If no linking is desired, simply set this as 0.
    logim : BOOL, optional
        Do you want the RidgeFinder to operate on the image in log space?
        The default is False.

    Returns
    -------
    Ridges: Dict
        Dictionary containing all ridges found in an image
        
    '''

    ################################################################
    #These are the Parameters to change to work with the RF        #
    ################################################################
    
    ## Creates the log(img) if that's what we want to work with
    ## Otherwise, it leaves the image unchanged
    if logim:
        c = 255/np.log(1+np.max(img))
        img2 = c *(np.log(img+1))
    else:
        img2 = img  
    
    ## Run Ridgefinder
    px, py, nx, ny, eigvals, valid = points_out = RF.find_points(img2, sigma=sigma, l_thresh = lthresh, u_thresh=uthresh)
    lines_before, junctions = RF.compose_lines_from_points(points_out)
    
    ## Link the Ridges
    nlines = RF.linklines(lines_before,minlen,linkthresh)
    lines=lines_before

    ##Create the dataframe which will hold the ridges
    Ridges = {}
    ##Run through all ridges found in image
    

    ##Create and plot the splinefit for all linked ridgepoints            
    for i, line in enumerate(nlines):
        if len(line[1]) > minlen:
            
                x = px[line[1], line[0]]
                y = py[line[1], line[0]]   
                
                ##Get the splinefit for the image
                try:
                    new_points1,der_points1 = RF.getspline(x,y,ss=100)
                    Ridges[i] = new_points1 #= pd.concat([Ridges,Ridgescoord],axis=1)
                    
                except Exception as e:
                    continue
#                     print(e)

    return Ridges


def gauss_kernel(size, sigma): 
    """
    Quantitative approximation of a 2D Gaussian kernel
    """
    x, y = np.mgrid[-size[0]//2 + 1:size[0]//2 + 1, -size[1]//2 + 1:size[1]//2 + 1]
    g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g/g.sum()

def fft(im):
    return np.fft.fftshift(np.fft.fft2(im))

def ifft(im):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(im)))

def filter_holes(im, sigma):
    fft_im = fft(im)
    masked_im = gauss_kernel(im.shape, sigma) * fft_im
    return ifft(masked_im)
    


def Make_Master_Dark(dark_dir, noise_sig, num = 1):
    '''
    Create a master dark from num darks from dark_dir, clipping outlier 
    pixels with intensities above noise_sig * noise.
    '''
    darks = io.imread(glob.glob(f'{dark_dir}*.MTIFF')[num],plugin='pil')

    
    master_dark = np.mean(darks, axis = 0) # Replace x with the appropriate axis
    noise = np.std(darks, axis = 0) # Replace x with the appropriate axis
    darks = darks.astype(np.float64)
    
    x = noise_sig*noise
    darks[darks > master_dark + x] = np.nan # Replace x with the appropriate threshold
    darks[darks < master_dark - x] = np.nan # Replace x with the appropriate threshold
    
    master_dark = np.nanmean(darks, axis = 0) # Replace x with the appropriate axis
    noise = np.nanstd(darks, axis = 0) # Replace x with the appropriate axis
    return master_dark, noise