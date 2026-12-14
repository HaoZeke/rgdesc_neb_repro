# rgdesc + rgsaddle Reproducibility Package (`rgdesc_neb_repro`)

Reproducible **Snakemake** benchmark companion for Riemannian descriptor-space
Nudged Elastic Band (`OmniPotentRPC/rgdesc` `v0.1.1`, `OmniPotentRPC/rgsaddle`
`v1.1.1`, `OmniPotentRPC/rgconf` `v0.3.0`).

> **Visibility:** Private during active manuscript drafting. Transitions to public
> (with Zenodo DOI and public Hugging Face dataset `rgoswami/rgdesc-neb-repro`)
> upon preprint / journal submission.

## Running on `elja` (pure Snakemake + Slurm executor plugin)

```bash
rsync -az --exclude target --exclude .pixi --exclude results ./ elja:~/var/scratch/rgdesc_neb_repro/
ssh elja 'cd ~/var/scratch/rgdesc_neb_repro && ~/.pixi/bin/pixi run bench-elja'
```

## Regenerating figures & TeX macros locally from archived records

```bash
pixi run fetch
pixi run figures
```

## Archiving to private Hugging Face dataset

```bash
pixi run publish-hf
```

`scripts/publish_data.py` refuses upload unless `rgoswami/rgdesc-neb-repro` is confirmed `private=True`.
