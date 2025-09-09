from parameter_extraction_2 import parameter_extraction
from os import sys

run = sys.argv[1]
date = run.split('.')[0].split('_')[-1][:6]
fnum = sys.argv[2]
outdir = sys.argv[3]
flatdir= sys.argv[4]
masterdark = '/mercury/data2/jschueler1/dark/master_dark_230803.npz'
masterdarksigma = '/mercury/data2/jschueler1/dark/master_dark_sigma_230803.npz'
# flatmap = f'/home/ppd/tillyeg01/Flatmap_{date}.npy'

parameter_extraction(run = run,fnum = fnum, outdir = outdir, flatmap = flatdir, masterdark = masterdark, masterdarksigma = masterdarksigma)
# parameter_extraction(run = run,fnum = fnum, outdir = outdir, flatmap = flatdir, masterdark = masterdark, masterdarksigma = masterdarksigma)

# parameter_extraction(run = run,fnum = fnum, outdir = outdir, flatmap = flatdir, masterdark = masterdark, masterdarksigma = masterdarksigma,maskthresh = 0.02, ARthresh = 20,binned=True)
