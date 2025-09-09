import os

path = '/mercury/data2/jschueler1/allYolo_230809_weights/'
date = [fi for fi in sorted(os.listdir(path)) if '23' in fi]
subpath = [path+fi for fi in date if int(fi[-2:]) % 2 == 1] #pick odd dates where Migdal candidate analysis was performed
print(subpath)
runs = []
for p in subpath: #Grab the runs on these dates
    runs += [fi for fi in sorted(os.listdir(p)) if 'DD'  in fi and '.feather' not in fi]

'''Submit batch jobs for these runs'''
for run in runs:
    try:
        date = run[run.find('T')-6:run.find('T')]
        subdate = date[:-2]
        outdir = '/opt/ppd/scratch/tillyeg01/%s/%s/'%(subdate,date)
        if not os.path.exists(outdir): #Make output directory if it doesn't exist
            os.makedirs(outdir)
        outfile = outdir+'%s_alignmentList.feather'%(run)
        com = 'bqsub -s 8GB python3 makeAlignmentList.py %s %s'%(run,outfile)
        #print(com) #for debugging
        os.system(com)
    except:
        print("Something went wrong with run %s"%(run))
