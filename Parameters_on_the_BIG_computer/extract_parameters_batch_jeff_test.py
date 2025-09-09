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
import time
from pathlib import Path

run = sys.argv[1]

date = run[run.find('T')-6:run.find('T')]
subdate = date[:-2]

'''Find yolo and image directories'''
yolodir = '/pnfs/pp.rl.ac.uk/data/gridpp/migdal/%s/%s/%s/yolo_outfiles/with_pixel_hits/'%(subdate,date,run)
imdir = '/pnfs/pp.rl.ac.uk/data/gridpp/migdal/%s/%s/%s/images/'%(subdate,date,run)

'''Get file numbers in YOLO directory. We use the YOLO directory
so that we ensure that we only have file numbers where both YOLO
and image files exist'''
fnums = [fi[-12:-8] for fi in sorted(os.listdir(yolodir)) if '.feather' in fi and '.bz2' not in fi]

if len(fnums) == 0:
    raise ValueError("There are no YOLO files for this run")

'''Define output directory for this specific run. Directory will be made if it doesn't exist'''
outdir = '/opt/ppd/scratch/jschueler1/elizabeth_output/%s/%s/%s/'%(subdate,date,run)
if not os.path.exists(outdir):
    os.makedirs(outdir)

'''Loop through all filenumbers and submit a job'''
for i,fnum in enumerate(fnums):
    '''run_parameter_Extraction.py simply takes these three arguments'''
    out = os.system('bqsub -s 8GB python3 run_parameter_extraction.py %s %s %s'%(run,fnum,outdir))
    if i % 100 == 0 and i > 0: #After 100 file submissions, delete the python3 output
        print("Cleaning output files")
        time.sleep(30)
        for filename in Path(".").glob("python3.o*"): 
            filename.unlink() #delete file
print("Waiting 300 seconds then cleaning directory")
time.sleep(300)
for filename in Path(".").glob("python3.o*"): #Find remaining python3.o files and delete
    filename.unlink()
