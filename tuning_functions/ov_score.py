#bin the smooth animal's position and spikes into bins of distance (bin_size) and angle (10 degrees in Anderssen et al., 2003).
#firing rate for each distance and angle bin is calculated as n spikes per bin / time spent in bin
#the maps are circularly smoothed with a 2D Gaussian kernel with s.d. of 1.5 bins (for both distance and angle)

#the OV score is calculated as Pearson correlation between maps across different object position experiment epochs. 
#this is a concervative masure to ensure that the object's position at a specific distance and angle is encoded by the cell.

#I believe this could also be used to calculate the egocentric bearing cells as they are just not distance tuned. 

#to find the significant tuning cut-off values, the entire spike timestamp sequnce is circularly shifted relative to the positional sequence by a random number, wrapping around the session,
#The shift amount is drawn from the unifrom distribution such that p(t_shift) = 1/(b-a), where a is the minimum shift (e.g., 20 seconds in Anderssen et al., 2003) and b is the maximum shift (e.g., total recording time - 20 second).
#this is done based on cell-by-cell basis, at least 200 shuffles.
#set the significance threshold for the tuning value and save whether the cell meets that (they used 99th percentile in Anderssen et al., 2003)