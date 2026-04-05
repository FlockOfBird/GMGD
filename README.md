# ChemBERTa Latent Diffusion for BBBP-Guided SMILES Generation

This repository now implements the pipeline described in [chemberta2_diffusion_decoder_pipeline.tex](/gpuhome/foroogh/diffusion/chemberta2_diffusion_decoder_pipeline.tex)

The implemented design follows the recommended first version from the new document:

- a frozen pretrained ChemBERTa-family encoder that maps SMILES to continuous embeddings
- a trainable embedding-to-SELFIES Transformer decoder
- an unconditional latent diffusion model trained on ChemBERTa embeddings
- a BBBP classifier head for final property scoring
- a separate latent property head for differentiable guidance during sampling

## Pipeline

The end-to-end flow is:

`SMILES -> ChemBERTa encoder -> pooled embedding z0 -> latent diffusion -> guided denoised embedding z_hat -> Transformer decoder -> SELFIES -> SMILES -> RDKit validation`

The representation path used by the implemented decoder pipeline is:

`SMILES -> ChemBERTa embeddings -> SELFIES decoder target -> SELFIES-to-SMILES -> RDKit validation`

Final BBBP evaluation is done by scoring generated SMILES with:

`generated SMILES -> ChemBERTa encoder -> BBBP classifier head`

## Implemented Modules

- `molecule_diffusion/encoder.py`: loads a pretrained ChemBERTa-family encoder through `transformers.AutoModel`, applies mean or CLS pooling, and prepares cached embeddings.
- `molecule_diffusion/tokenizer.py`: loads the ChemBERTa tokenizer for encoder inputs and builds the SELFIES vocabulary for decoder targets.
- `molecule_diffusion/data.py`: loads BBBP data, cleans SMILES with RDKit, applies optional canonicalization, and supports scaffold or stratified splitting.
- `molecule_diffusion/decoder.py`: trainable Transformer decoder that reconstructs SELFIES from ChemBERTa embeddings and supports latent corruption during training.
- `molecule_diffusion/diffusion.py`: DDPM schedule and residual MLP denoiser operating on fixed-dimensional ChemBERTa embeddings.
- `molecule_diffusion/classifier.py`: BBBP classifier head trained on ChemBERTa embeddings for final property evaluation.
- `molecule_diffusion/property_head.py`: latent-space BBBP head used for differentiable guidance during diffusion sampling.
- `molecule_diffusion/guidance.py`: latent guidance gradient and guidance-strength schedule.
- `molecule_diffusion/sampling.py`: guided reverse diffusion, multi-candidate SELFIES decoding, RDKit validation, and validity-first reranking.
- `molecule_diffusion/evaluation.py`: validity, uniqueness, novelty, scaffold diversity, and BBBP success metrics.
- `molecule_diffusion/trainer.py`: staged training loops and checkpoint IO.
- `molecule_diffusion/main.py`: CLI entrypoint for staged training, sampling, and evaluation.

## Data Processing

The default dataset is [data/bbbp_properties.csv](/gpuhome/foroogh/diffusion/data/bbbp_properties.csv). The loader keeps only two columns:

- `SMILES`
- `Class`

The implemented preprocessing then:

- drops rows with missing `SMILES` or `Class`
- converts `Class` to `float`
- strips SMILES strings
- optionally canonicalizes SMILES with RDKit
- drops invalid SMILES with RDKit
- removes empty strings
- removes duplicate molecules by `SMILES`

RDKit is required by the codebase. The default split strategy is scaffold splitting, and stratified splitting remains available as an explicit CLI choice.

After SMILES cleaning, the embedding-preparation stage converts molecules to SELFIES and drops any rows that cannot be represented in SELFIES.

## Embedding Stage

The new implementation uses a pretrained encoder instead of a learned SMILES encoder. The encoder is loaded from Hugging Face with `AutoModel`, and the tokenizer is loaded with the matching `AutoTokenizer`.

The code is written for ChemBERTa-family checkpoints. The default CLI value is:

- `DeepChem/ChemBERTa-100M-MLM`

If you already have a specific ChemBERTa-2 checkpoint you want to use, pass it through `--encoder-name`.

For each tokenized SMILES sequence, the encoder returns hidden states and pools them into a single fixed-dimensional embedding using either:

- mean pooling, or
- CLS pooling

The default is mean pooling. In the recommended first version, the encoder is frozen during the rest of the pipeline.

## Trained Models

This implementation has four trained models, plus one frozen reusable encoder.

The reusable encoder is the pretrained ChemBERTa model. Its input is tokenized SMILES and its output is a pooled embedding `z0`. It is not trained by default in this implementation.

The decoder is the `EmbeddingToSelfiesDecoder`. Its input is a ChemBERTa embedding. Its output is an autoregressive SELFIES token distribution over a training-set SELFIES vocabulary. Its objective is teacher-forced cross-entropy reconstruction of SELFIES targets. During training, the same target SELFIES sequence is also reconstructed from a noisy latent `z0 + noise`, which implements the latent-corruption robustness requirement from the new plan.

The diffusion model is the `LatentDenoiser`. Its inputs are noisy embeddings `zt` and timesteps `t`. Its output is predicted Gaussian noise. Its objective is mean squared error between the predicted noise and the true injected noise.

The BBBP classifier is the `BBBPClassifier`. Its input is a ChemBERTa embedding derived from a SMILES string. Its output is a BBBP logit and probability. Its objective is binary cross-entropy on the BBBP labels. This model is used for final property evaluation of decoded samples.

The latent guidance model is the `LatentPropertyHead`. Its input is a latent embedding. Its output is a BBBP logit and probability in latent space. Its objective is either:

- binary cross-entropy on BBBP labels, or
- mean squared error distillation from the BBBP classifier probabilities

The default implementation supports both, with supervised label training as the simpler path.

## Guidance Implementation

The pipeline is using a latent-space property head for differentiable guidance.

During sampling, the diffusion model performs the normal DDPM reverse update to compute the mean of the next latent step. If a latent property head is available, the code computes the gradient of the positive BBBP score with respect to the current latent:

- the current latent `zt` is marked differentiable
- the latent property head produces a positive-class logit
- the gradient of that logit with respect to `zt` is computed
- the reverse update is shifted by a scaled version of that gradient

The implemented guided update is:

`reverse_mean + lambda_t * grad_z score(z_t)`

where `lambda_t` follows the schedule:

`lambda_t = lambda_max * (1 - t / T)^gamma`

This keeps the guidance weak at early noisy steps and stronger later in denoising, matching the intended behavior from the specification.

## Training Order

The CLI is organized around the staged training plan from the document.

### Stage A: Prepare Embeddings

This stage:

- tokenizes all split SMILES with the ChemBERTa tokenizer
- encodes them with the frozen ChemBERTa encoder
- converts cleaned SMILES to SELFIES
- builds the SELFIES decoder vocabulary from the training split
- stores token ids, attention masks, labels, SELFIES targets, and pooled embeddings in `embedding_cache.pt`

Command:

```bash
python -m molecule_diffusion prepare-embeddings --dataset-path data/bbbp_properties.csv
```

### Stage B: Train the Decoder

This stage trains the Transformer decoder as a reconstruction model first, before diffusion is trained. The training pairs are `(embedding, SELFIES)`, and the decoder is optimized with teacher forcing plus latent corruption. The decoder is the fragile part of the pipeline, so this stage should be validated carefully before diffusion is trusted.

Command:

```bash
python -m molecule_diffusion train-decoder --dataset-path data/bbbp_properties.csv --epochs 10
```

### Stage C: Train the Latent Diffusion Model

This stage trains the residual MLP denoiser on the cached ChemBERTa embeddings. The code now requires a trained decoder checkpoint before diffusion training is allowed to start.

Command:

```bash
python -m molecule_diffusion train-diffusion --dataset-path data/bbbp_properties.csv --epochs 10
```

### Stage D: Train the BBBP Classifier

This stage trains the BBBP classifier head on ChemBERTa embeddings for final SMILES scoring.

Command:

```bash
python -m molecule_diffusion train-classifier --dataset-path data/bbbp_properties.csv --epochs 10
```

### Stage E: Train the Latent Property Head

This stage trains the latent guidance head on embeddings. It can use labels directly or distill from the classifier.

Command:

```bash
python -m molecule_diffusion train-latent-head --dataset-path data/bbbp_properties.csv --epochs 10
```

If you want to distill from the classifier scores instead of training directly on labels:

```bash
python -m molecule_diffusion train-latent-head --dataset-path data/bbbp_properties.csv --epochs 10 --distill-latent-head
```

### Full Pipeline

To run all stages in order:

```bash
python -m molecule_diffusion train-all --dataset-path data/bbbp_properties.csv --epochs 10
```

## Sampling

Sampling starts from Gaussian noise in latent space, runs reverse diffusion, applies latent guidance if the latent head checkpoint exists, and then decodes each final latent into multiple SELFIES candidates.

Each decoded candidate is processed in this order:

- convert SELFIES back to SMILES
- check SMILES parse success with RDKit
- check RDKit sanitization success
- check chemistry consistency, including valence and aromaticity consistency
- canonicalize valid molecules

Candidates are reranked by validity first and BBBP score second. The BBBP score used for reranking comes from the ChemBERTa-based BBBP classifier on the decoded SMILES.

The sampling output file stores one selected record per latent with these columns:

- `SMILES`
- `SELFIES`
- `rdkit_valid`

After sampling, the code also computes the generated-molecule evaluation metrics immediately and stores them in `metrics.json` under the `evaluation` section.

Command:

```bash
source .venv/bin/activate
python -m molecule_diffusion sample --num-samples 64 --guidance-max 1.0 --guidance-gamma 1.0
```

Key sampling controls:

- `--guidance-max`: maximum guidance strength
- `--guidance-gamma`: controls how fast guidance ramps up over denoising steps
- `--num-candidates-per-latent`: number of decoded candidates generated and reranked for each latent
- `--temperature`: decoder generation temperature

## Evaluation

The evaluation path scores generated SMILES with the BBBP classifier and reports:

- validity
- uniqueness
- novelty
- mean BBBP probability
- success rate at `p > 0.5`
- stricter success rate at `p > 0.8`
- scaffold diversity

Command:

```bash
source .venv/bin/activate
python -m molecule_diffusion evaluate --samples-path artifacts/samples.csv
```

This command recomputes and overwrites the `evaluation` section in `metrics.json` from an existing sample file.

## Artifacts

By default the pipeline writes the following files under `artifacts/`:

- `artifacts/run_config.json`
- `artifacts/embedding_cache.pt`
- `artifacts/checkpoints/decoder.pt`
- `artifacts/checkpoints/diffusion.pt`
- `artifacts/checkpoints/classifier.pt`
- `artifacts/checkpoints/latent_head.pt`
- `artifacts/samples.csv`
- `artifacts/metrics.json`

## Main Defaults

Default choices:

- frozen encoder
- mean-pooled ChemBERTa embeddings
- Transformer decoder with latent memory tokens and SELFIES targets
- latent corruption during decoder training
- unconditional latent diffusion
- latent-space property head for differentiable guidance

## Notes

- The exact pretrained encoder checkpoint is configurable; the CLI default is a ChemBERTa-family model name, but you can substitute another compatible checkpoint.
- RDKit is a required dependency for data cleaning, validity checks, and scaffold-based evaluation.
- SELFIES is a required dependency because the decoder target is SELFIES rather than raw SMILES.
