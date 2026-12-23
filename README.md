# SilkMA-Datasets
Silkworms produce silk cocoons composed of two proteins: fibroin and sericin. To prepare methacrylated silk fibroin (SilkMA), these proteins must first be separated as thoroughly as possible to obtain pure fibroin; pure fibroin is widely used in materials science and tissue engineering due to its biocompatibility and high mechanical strength.The synthesis process for SilkMA depends on numerous parameters, including temperature, pH, chemical agents, washing methods, agitation and processing duration. SilkMA datasets were compiled from the literature and analyzed using a machine learning regression approach. Variables such as processing duration, chemical agents and temperature were defined as inputs, while the degree of methacrylation (DoM) was set as the output.

# Regression Dataset for the Synthesis of Methacrylated Silk Fibroin (SilkMA)
The variables in the SilkMA datasets are presented below:

article_title(Meta): It refers to the titles of articles compiled from the literature.

degumming_silk_amount(Input): It indicates the amount of raw silk used in the degumming process, expressed in grams (g).

degumming_time(Input): It indicates the duration, in minutes (min), for which silk is subjected to the degumming process.

degumming_Na2CO3(Input): It refers to the molar concentration (M) of the primary chemical used in the degumming process.

sf_concentration(Input): It is the proportion of silk fibroin used in the solution, expressed as a percentage (%).

dissolution_temperature(Input): It refers to the temperature, expressed in °C, applied during the dissolution of silk fibroin in a solvent.

dissolution_time(Input): It indicates the duration, in hours (h), applied for dissolving silk fibroin in a solvent.

methacrylating_agent(Input): The type of chemical used for the methacrylation of silk fibroin is expressed using the code "GMA:0, MA=1".

agent_amount(Input): It expresses the amount of methacrylation agent used in the methacrylation reaction in terms of millimoles per gram of silk fibroin (mmol/g).

reaction_temperature(Input): Indicates the temperature at which the methacrylation reaction is carried out, expressed in °C.

stirring_speed(Input): It expresses the stirring speed applied during the methacrylation reaction in terms of revolutions per minute (rpm).

reaction_time(Input): It expresses the total duration of the methacrylation reaction in hours (h).

dialysis_time(Input): It indicates, in days, the duration of the dialysis process carried out to remove free chemicals and low-molecular-weight components following the reaction.

MWCO_Lower(Input): Lower Molecular Weight Cut-Off, refers to the lower limit of the molecular weight cut-off range of a dialysis membrane, expressed in kDa (kilodaltons).

MWCO_Upper(Input): Upper Molecular Weight Cut-Off, refers to the upper limit of the molecular weight cut-off range for a dialysis membrane, expressed in kDa (kilodaltons).

degree of methacrylation (Output): It expresses, as a percentage (%), the proportion of functional groups on silk fibroin that have been modified via methacrylation.

# SilkMA_01_Supported Table 
It includes all entries compiled from the literature; however, since DoM values ​​are unavailable for many of these, a regression analysis could not be performed.
# SilkMA_02_Raw_Literature
The records include reported DoM values; however, some synthesis input parameters are missing. These gaps can be filled using mean values ​​to perform a regression analysis.
# SilkMA_03_Protocol_Filled
Prior to the regression analysis, missing input parameters were imputed with standard protocol values for the regression. These added standard protocol values ​​are indicated in red.
# SilkMA_04_Protocol_Adjusted
Based on the assumption that gaps in the dataset limit regression performance, an alternative approach is proposed, which involves a 20% adjustment to the synthesis parameters and the removal of outliers. The changes made are highlighted in green color.

# Training
The training code for applying tree-based regression algorithms to SilkMA datasets is provided under the name "ML Training."
Additionally, training code for an artificial neural network with a 16-8-1 architecture is provided under the name "ANN Training."
















