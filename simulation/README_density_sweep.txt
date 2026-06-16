DENSITY SWEEP — how to reproduce the nine scenarios
====================================================
The omnetpp.ini in this folder is the configuration used in the study.
To reproduce all nine vehicle densities, set the number of vehicles to each
of the following values and run the simulation with 5 repetitions (seeds) each:

    8, 16, 32, 52, 64, 72, 82, 115, 156

The service area (playgroundSize) was set to 400 m x 400 m (0.16 km^2),
giving densities of approximately 50 to 975 vehicles/km^2.

All radio parameters were kept at the validated defaults of the Simu5G
NR vehicular (cars) highway scenario. Only the vehicle count and the
number of repetitions were modified.
