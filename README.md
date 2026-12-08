# Crop Disease Detection

Detecting crop diseases from leaf photos, for Zambian farmers.

## Problem
Farmers may not have quick access to someone who can identify a crop disease. The goal is a tool that works from a phone photo, offline.

## Status
Work in progress. No phone app yet.

- Baseline: MobileNetV2, trained in C++ (LibTorch)
- Crops in the baseline: maize, potato, cassava, beans, onion
- Test accuracy: 84.8% (macro recall 86.8%) on a held-out split of the datasets

## Limitations
- Test-split accuracy is not field accuracy
- Cassava was the weakest in the baseline
- A later model version did poorly on maize field images
- 
   ## Experiment: potato LoRA
  -A LoRA adapter for Qwen3-VL-2B-Instruct (a vision-language model), made on Kaggle for potato leaf images.

- Informal tests on internet photos: promising, but it makes mistakes
- No measured accuracy yet
- Too heavy for low-end phones, so it is not the offline model

## Next
- Focus on potato first
- Test on real farm photos
- Build an offline phone demo

## Credits
- Datasets: starter-plantvillage-dataset,PlantVillage PotatoPlants
- Tools: PyTorch/LibTorch
- AI assistants were used for guidance
