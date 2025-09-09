'''Script creates a list of image-to-daq event-alignment indices for a given run and outputs this into a feather file. Meant to be used fora batch job that loops over all runs'''

import pymigdal as pym
import sys 
import os


run = sys.argv[1]
outfile = sys.argv[2]

date = run[run.find('T')-6:run.find('T')]
subdate = date[:-2]
path = '/pnfs/pp.rl.ac.uk/data/gridpp/migdal/%s/%s/%s'%(subdate,date,run) #path for pymig
impath = path + '/images/' #path for counting frames

NFrames = len([fi for fi in os.listdir(impath) if '.MTIFF' in fi and '.bz2' not in fi]) * 200 #This assumes all MTIFFs have 200 frames. I can make this more accurate if needed

ds = pym.Dataset(path)

indices = pd.Series([ds.frame_to_daq[i] for i in range(0,NFrames)])

indices.to_feather(outfile)
