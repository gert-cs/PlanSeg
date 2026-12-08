# Final Deliverables

- **Start here: [README](README.md).** Project overview, methods, results, discussion, data access, and reproduction instructions.
- **Project implementation:** [classical image processing](classical/), [U-Net](unet/), and [SAM3 LoRA source](sam3_planseg/). The U-Net checkpoint has been evaluated again; the SAM3 end-to-end reproduction has not yet been independently verified.
- **Organized source code:** Model implementations are grouped by method; [tests](tests/), [notebooks](notebooks/), [data-interface code](data_pipeline/handoff/), and [results](results/) are in their respective directories. The clean Colab notebooks for [U-Net D](notebooks/PlanSeg_UNetD_clean.ipynb) and [SAM3](notebooks/PlanSeg_SAM3_clean.ipynb) have not yet been run end to end.
- **Technical documentation:** [Implementation and data guide](docs/IMPLEMENTATION.md), [technical report and discussion](docs/REPORT.md), and [SAM3 setup and artifact status](sam3_planseg/README.md).
- **Dataset and access:** [Original CubiCasa5K dataset](https://zenodo.org/records/2613548), [prepared images and masks](https://drive.google.com/drive/folders/1OpACKByL5KgAyWkhdRskTAhZ2UaxUWFv), and [data interface](data_pipeline/handoff/). Independent reader access to the prepared folder still needs verification.
- **Testing and evaluation:** [Test results and case analysis](README.md#test-set-comparison), [U-Net D metrics](results/unet_phase3/exp_D/test_metrics.json), and [SAM3 LoRA metrics](results/sam3_lora/test_epoch10_threshold0.5.json). The consolidated [final evaluation](docs/FINAL_EVALUATION.md) remains reserved for team completion.
- **Individual contributions:** [Team member contributions](README.md#individual-contributions).
