#!/usr/bin/env python3
"""Download five JUMP channels and render fixed-range ImageJ Composite Max RGB."""

import csv
import json
import os
from pathlib import Path
from .output import figure_stem
import re
import subprocess
from urllib.parse import urlparse

os.environ.setdefault('MPLCONFIGDIR', '/tmp/jump_pilot_image_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tifffile

S3_METADATA = 's3://cellpainting-gallery/cpg0000-jump-pilot/source_4/workspace/load_data_csv/'
CHANNELS = ['DNA', 'ER', 'RNA', 'AGP', 'Mito']
from .imagej_composite import FIJI_DISPLAY, prepare_imagej, render_composite_max

# LUT names, rather than RGB multipliers: AGP uses the full Orange Hot table.
COLORS = {channel: FIJI_DISPLAY[channel]['lut'] for channel in CHANNELS}
INDEX_COLUMNS = ['Source', 'Batch', 'Plate', 'Well', 'Treatment', 'Pert_IName',
                 'Perturbation_Category', 'Cell_Line', 'Timepoint']


def aws_copy(source, destination, recursive=False):
    command = ['aws', 's3', 'cp']
    if recursive:
        command.append('--recursive')
    command += [source, str(destination), '--no-sign-request', '--only-show-errors']
    print('Downloading:', source, flush=True)
    subprocess.run(command, check=True)


def build_index(annotation, output):
    """Cache well-level annotations instead of rescanning the 2 GB channel table."""
    parts = []
    for chunk in pd.read_csv(annotation, usecols=INDEX_COLUMNS, dtype=str,
                             keep_default_na=False, chunksize=100_000):
        parts.append(chunk.loc[chunk.Source.eq('source_4')].drop_duplicates())
    frame = pd.concat(parts, ignore_index=True).drop_duplicates()
    temporary = output.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(output)
    print(f'Indexed {len(frame):,} perturbation wells: {output}', flush=True)
    return frame


def find_candidates(args):
    args.index_dir.mkdir(parents=True, exist_ok=True)
    index = args.index_dir / 'jump_pilot_well_index.csv'
    signature_file = args.index_dir / 'jump_pilot_well_index_source.json'
    stat = args.annotation.stat()
    signature = dict(path=str(args.annotation.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    cached_signature = json.loads(signature_file.read_text()) if signature_file.exists() else None
    if args.rebuild_index or not index.exists() or signature != cached_signature:
        table = build_index(args.annotation, index)
        signature_file.write_text(json.dumps(signature, indent=2) + '\n')
    else:
        table = pd.read_csv(index, dtype=str, keep_default_na=False)
    if args.compound:
        # Permit spelling variants such as CCG50014 and CCG-50014.
        normalize = lambda value: re.sub(r'[^a-z0-9]', '', value.casefold())
        wanted = normalize(args.compound)
        match = table.Pert_IName.map(normalize).eq(wanted)
    else:
        wanted = args.gene.strip().casefold()
        # Compound target annotations may contain multiple symbols. Never split hyphens.
        match = table.Treatment.map(lambda value: wanted in
                                    [g.strip().casefold() for g in re.split(r'[;,|]', value)])
    match &= table.Perturbation_Category.str.casefold().eq(args.perturbation_type)
    if args.cell_line:
        match &= table.Cell_Line.str.casefold().eq(args.cell_line.casefold())
    for column, value in [('Plate', args.plate), ('Well', args.well),
                          ('Batch', args.batch), ('Timepoint', args.timepoint)]:
        if value is not None:
            match &= table[column].str.casefold().eq(str(value).casefold())
    selected = table.loc[match].sort_values(['Batch', 'Plate', 'Well']).drop_duplicates()
    if selected.empty:
        raise ValueError(f'No matching annotation for {args.compound or args.gene}/{args.perturbation_type}; '
                         'check cell line, gene symbol and other filters. '
                         'Compound results refer to annotated targets, not gene knockout.')
    # Some channel annotations repeat a physical well with/without a target label.
    keys = [c for c in selected.columns if c != 'Treatment']
    return selected.groupby(keys, as_index=False, sort=False, dropna=False).agg(
        {'Treatment': lambda values: ';'.join(sorted({v for v in values if v}))})


def download_channel(url, destination):
    if not url.startswith('s3://cellpainting-gallery/'):
        raise ValueError(f'Unexpected image URL: {url}')
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + '.part')
        aws_copy(url, temporary)
        if temporary.stat().st_size == 0:
            raise ValueError(f'Empty download: {url}')
        temporary.replace(destination)
    image = tifffile.imread(destination)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError(f'Expected a finite 2D channel image: {destination}, {image.shape}')
    return image


def save_display_image(values, stem, dpi):
    """Save an 8-bit color PNG with the requested DPI metadata."""
    values = np.clip(values, 0, 1)
    Image.fromarray(np.rint(values * 255).astype('uint8')).save(
        stem.with_suffix('.png'), dpi=(dpi, dpi))


def timepoint_tag(annotation):
    value = str(annotation.get('Timepoint', '')).strip()
    if not value:
        return 'time_unknown'
    try:
        value = format(float(value), 'g')
    except ValueError:
        pass
    return re.sub(r'[^A-Za-z0-9_-]', '_', value) + 'h'


def render_field(row, annotation, folder, args):
    """Download/cache raw TIFFs, then use the actual ImageJ Composite Max renderer."""
    folder.mkdir(parents=True, exist_ok=True)
    raw_folder = folder / 'raw'
    raw_folder.mkdir(exist_ok=True)
    channel_info, channel_paths = [], {}
    time_tag = timepoint_tag(annotation)
    shape = None
    for channel in CHANNELS:
        url = row[f'URL_Orig{channel}']
        source_name = Path(urlparse(url).path)
        path = raw_folder / f'{source_name.stem}_{time_tag}{source_name.suffix}'
        legacy = (folder.parents[3] / annotation['Plate'] / annotation['Well'] /
                  folder.name / 'raw' / source_name.name)
        if not path.exists() and legacy.is_file():
            os.link(legacy, path)
        image = download_channel(url, path)
        if image.dtype != np.uint16:
            raise ValueError(f'ImageJ fixed ranges require 16-bit unsigned TIFFs: {path}')
        if shape is not None and image.shape != shape:
            raise ValueError('Channel image dimensions do not match')
        shape = image.shape
        channel_paths[channel] = path
        display = FIJI_DISPLAY[channel]
        channel_info.append(dict(channel=channel, s3_url=url, local_tiff=str(path.resolve()),
                                 dtype=str(image.dtype), shape=list(shape),
                                 raw_min=float(image.min()), raw_max=float(image.max()),
                                 display_low=display['minimum'], display_high=display['maximum'],
                                 imagej_channel=display['channel_number'], lut=display['lut']))
    rendering = render_composite_max(channel_paths, folder, time_tag, args)
    # Montage layout only: all colored pixels and the merged pixels come from ImageJ.
    colored = []
    for channel in CHANNELS:
        with Image.open(folder / f'{channel}_color_{time_tag}.png') as image:
            colored.append(np.asarray(image.convert('RGB')))
    with Image.open(folder / f'merged_rgb_{time_tag}.png') as image:
        merged = np.asarray(image.convert('RGB'))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, channel, rgb in zip(axes.flat, CHANNELS, colored):
        ax.imshow(rgb)
        ax.set_title(f'{channel} ({COLORS[channel]})')
        ax.axis('off')
    axes.flat[-1].imshow(merged)
    axes.flat[-1].set_title('Merged RGB (ImageJ Composite Max)')
    axes.flat[-1].axis('off')
    fig.suptitle(f'{args.compound or args.gene} | {args.perturbation_type} | {annotation["Cell_Line"]} | {time_tag}\n'
                 f'{annotation["Plate"]} / {annotation["Well"]} / site {row["Metadata_Site"]}')
    fig.tight_layout(rect=[0, 0, 1, .94])
    panel_stem = figure_stem(folder / f'channels_and_merged_{time_tag}')
    panel_path = panel_stem.with_suffix('.png')
    fig.savefig(panel_path, dpi=args.dpi)
    plt.close(fig)
    manifest = dict(annotation=annotation, site=row['Metadata_Site'],
                    load_data_row=row, channels=channel_info,
                    display=dict(dpi=args.dpi, native_image_shape=list(shape),
                                 montage_inches=[12, 8], output_format='PNG', bits_per_sample=8,
                                 fixed_ranges=True, percentiles=None,
                                 per_channel_scaling='Fixed CPJUMP1 display ranges shared across fields',
                                 illumination_correction=False, merge=rendering['merge'],
                                 channel_averaging=False, global_normalization=False,
                                 note='Display-only fixed range mapping; original 16-bit TIFFs are retained.'),
                    imagej=rendering)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Finished: {panel_path}', flush=True)
    return dict(batch=annotation['Batch'], plate=annotation['Plate'], well=annotation['Well'],
                timepoint_hours=annotation['Timepoint'], site=row['Metadata_Site'],
                output_directory=str(folder.resolve()), render_mode='ImageJ Composite Max')
