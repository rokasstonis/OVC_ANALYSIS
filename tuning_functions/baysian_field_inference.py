'''
Bayesian field inference for object-vector cells like in Anderssen et al., 2021.
This is the first method used to find the object-vector cells in Anderssen et al., 2021. So that the feilds could be found even with lower firing rate and in teh presence of background noise.

the principle of the bayesian framework for field detection is calculating the probability distribution of the firing fields (influenced by the non-zero floor firing rate of the cells across the environmet).
then the firing fields are inferred by by finding peaks in the probability distribution and then testing whether these fields are present in the no-object trians and if they are moving together with the object in the object trials.
The goal is to find the probability distribution of cell's firing field across many loactions. 
P(field_x_y | spikes) = P(spikes | field_x_y) * P(field_x_y) / P(spikes)
Essentially, respresenting all animal's positions in environmet in dscrete bins, and then calculating the probability of the cell's firing field being in each bin given the spikes that were recorded.
It is assumed that spikes originate from a 2D Gaussian that represents the cells firing field and (b) a uniform non-zero floor that represents the cells tendency to produce noisy spikes anywhere in the environment

The steps described in the paper were:
- For each discretised position bin in the environmet

the point of having the two field detection algorithms is that the bayesian framework is more sensitive to low firing rate cells, but it is also more prone to false positives. The field novelty test is more conservative and is used to confirm the results of the bayesian framework;
however, it suffers from the reliability of detecting fields closer to the borders as animals inherently cannot explore the boundaries with as much bearing sampling. 
'''