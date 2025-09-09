'''Driver script for extracting Elizabeth's parameters using batch jobs.
The parameter_extraction() module from parameter_extraction.py does all
of the heavy lifting. Its inputs are the run name, file number, and output directory,
(optional inputs masterdark path, and masterdark sigma (noise) path). This script looks up all
file numbers for a given run where both images and YOLO files exist and then executes
separate batch_jobs that run run_parameter_extraction.py (script that simply calls the
parameter extraction module) To run this script, in the terminal type

python3 extract_parameters_batch.py <run_name>

For example:

python3 extract_parameters_batch.py MIG_DD_595V_230801T104931.DATA'''

import os
from os import sys
import glob
homedir = '/pnfs/pp.rl.ac.uk/data/gridpp/migdal/'

runs = glob.glob(f'{homedir}2[2-3]*/*[1,3,5,7,9]/*.DATA')
runnms = [nm.split('/')[-1] for nm in runs]

'''Loop through all filenumbers and submit a job'''
for name in runnms:
    '''run_parameter_Extraction.py simply takes these three arguments'''
    out = os.system('python3 extract_parameters_batch.py %s'%(name))
    os.system('rm -r python3.o*')
