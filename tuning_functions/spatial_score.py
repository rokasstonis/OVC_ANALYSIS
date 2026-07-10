#smooth the positional data using 35 point gaussian filter
#sort the coordinates into bin_size x bin_size bins
#after matching the spike timestamps to the positional timestamps, calculate the firing rate for each cell per each bin as n spikes per bin / time spent in bin
#the obtained map is then smoothed using a 2D Gaussian kernel with s.d. of two bins (bin_size) in both the x and the y directions

#spatial information rate (bits/spike) for each cells calculated as in Skaggs et al., 1997 sum(p_i * (lambda_i / lambda) * log2(lambda_i / lambda)) 
#where p_i is the probability of the animal being in bin i, lambda_i is the mean firing rate in bin i, and lambda is the overall mean firing rate
#the the spatial information content is calculated by normalization, dividing the spatial information rate by the overall mean firing rate, giving a measure of bits per spike


#to find the significant tuning cut-off values, the entire spike timestamp sequnce is circularly shifted relative to the positional sequence by a random number, wrapping around the session,
#The shift amount is drawn from the unifrom distribution such that p(t_shift) = 1/(b-a), where a is the minimum shift (e.g., 20 seconds in Anderssen et al., 2003) and b is the maximum shift (e.g., total recording time - 20 second).
#this is done based on cell-by-cell basis, at least 200 shuffles.
#set the significance threshold for the tuning value and save whether the cell meets that (they used 99th percentile in Anderssen et al., 2003)