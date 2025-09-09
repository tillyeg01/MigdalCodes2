# from MatchImageAndITO import MatchImageAndITO
from migYOLO.utils.get_valid_runs import get_runs
from migYOLO.db.valid_dates import get_dates
import pandas as pd
from os import sys
import os
import subprocess

date = sys.argv[1]
outdir = sys.argv[2]
local = int(sys.argv[3]) ## 0 is batch or 1 is not batch
# cutstr = sys.argv[4]


if len(sys.argv) != 4:
    raise ValueError('This requires 3 inputs on initialisation: date string in the form of YYMMDD, the directory where the dataframes will be stored, and locality (boolean: 0=submit to batch, 1 = run local)')

if 'home' in outdir:
    raise ValueError("Bad idea. Don't save to your home directory or you'll have to write a sad email to UKRI IT asking for more space.")


    
    

print("Generating list of valid runs...\n")
runs = get_runs(date,runType = 'DD', minFilesPerRun = 5q0)['run']

if local:
    for run in runs:
        subprocess.run(['python3', 'MatchImageAndITO.py', run, outdir])
        print('did it!')
else:
    working_dir = os.getcwd()

    with open("calibration_submit.sub", "w") as f:
        f.write(f"""\
        # Submit file for HTCondor

        executable = /opt/ppd/software/anaconda/envs/MIGDAL_Py310/bin/python
        log = logs/condor.log
        output = logs/output_$(Cluster)_$(Process).out
        error = logs/error_$(Cluster)_$(Process).err
        should_transfer_files = YES
        when_to_transfer_output = ON_EXIT
        transfer_input_files = {os.path.join(working_dir,'MatchImageAndITO.py')}
        request_memory = 8 GB

        """)
        for run in runs:
            f.write(f"arguments = MatchImageAndITO.py {run} {outdir}\n")
            f.write("queue\n")

    #Execute condor_submit file
    subprocess.run(["condor_submit", "calibration_submit.sub"])

