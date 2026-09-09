#the script loads ephys data and aligns it to the behavioural metric of choice to identify the cell's tunig

#then runs the appropriate tuning function to assess the cell's tuning and saves the results in a pickled object in the results folder for each session.
#inteded use is as follows: spatial_score, ov_score, ,baysian_field_inference, field_novelty_test, head_direction_score, ego_bearing_score, consider adding : speed, angular acceleration, linear acceleration, etc. as needed
#filter cells whose tuning is on the 99th percetile of the shuffle distribution to identify actually tuned cells.

#to make sure that the responses are vectorial, have an exclusion zone around the object - Anderssen used 2 bins