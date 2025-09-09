from parameter_extraction_2 import parameter_extraction
import numpy as np
import os
import pandas as pd

# run = 'MIG_DD_595V_230801T104931.DATA'
# fnum = '0249'
# outdir = '.'
# masterdark = '/home/ppd/jschueler1/master_dark_230803.npz'
# masterdarksigma = '/home/ppd/jschueler1/master_dark_sigma_230803.npz'

# parameter_extraction(run = run,fnum = fnum, outdir = outdir, masterdark = masterdark, masterdarksigma = masterdarksigma)

run = 'MIG_DD_595V_230801T104931.DATA'
date = run.split('.')[0].split('_')[-1][:6]
fnum = '0002'
outdir = '/mercury/data2/tilly/MigdalCodes/for_elizabeth/'
flatdir= '/home/ppd/tillyeg01/Flatmap_230605.npy'
masterdark = '/mercury/data2/jschueler1/dark/master_dark_230803.npz'
masterdarksigma = '/mercury/data2/jschueler1/dark/master_dark_sigma_230803.npz'
# flatmap = f'/home/ppd/tillyeg01/Flatmap_{date}.npy'

parameter_extraction(run = run,fnum = fnum, outdir = outdir, flatmap = flatdir, masterdark = masterdark, masterdarksigma = masterdarksigma)
