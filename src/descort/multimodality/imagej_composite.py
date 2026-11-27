"""Fixed CPJUMP1 LUT/ranges rendered by the genuine Fiji-distributed ImageJ core."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
from urllib.request import urlopen
import zipfile

FIJI_CHANNELS = ('Mito', 'AGP', 'RNA', 'ER', 'DNA')
FIJI_DISPLAY = {
    'Mito': dict(channel_number=1, lut='Red', minimum=1078, maximum=10191),
    'AGP': dict(channel_number=2, lut='Orange Hot', minimum=426, maximum=22225),
    'RNA': dict(channel_number=3, lut='Yellow', minimum=360, maximum=33716),
    'ER': dict(channel_number=4, lut='Green', minimum=238, maximum=14272),
    'DNA': dict(channel_number=5, lut='Cyan', minimum=238, maximum=20508),
}
_ASSETS = {
    'ij-1.54p.jar': ('https://sites.imagej.net/Fiji/jars/ij-1.54p.jar-20250219110715', 2586953),
    'Orange_Hot.lut': ('https://sites.imagej.net/Fiji/luts/Orange%20Hot.lut-20090918172547', 768),
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _asset(path, cache, name):
    path = Path(path).expanduser().resolve() if path else cache/name
    if not path.is_file():
        if path.name != name:
            raise FileNotFoundError('Custom ImageJ resource does not exist: ' + str(path))
        url, size = _ASSETS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.download')
        print('Preparing ImageJ resource:', url, flush=True)
        try:
            with urlopen(url, timeout=60) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output)
            if temporary.stat().st_size != size:
                raise ValueError('Unexpected resource size: ' + str(temporary))
            if name.endswith('.jar'):
                with zipfile.ZipFile(temporary) as archive:
                    if 'ij/CompositeImage.class' not in archive.namelist():
                        raise ValueError('Downloaded JAR is not an ImageJ core')
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
    if name.endswith('.jar'):
        with zipfile.ZipFile(path) as archive:
            if 'ij/CompositeImage.class' not in archive.namelist():
                raise ValueError('Invalid ImageJ JAR: ' + str(path))
    elif path.stat().st_size != 768:
        raise ValueError('Orange Hot LUT must contain 768 bytes')
    return path


def prepare_imagej(args):
    """Prepare pinned resources and compile the helper once; never called in dry run."""
    java_name = getattr(args, 'java_bin', 'java')
    java = shutil.which(str(java_name))
    if java is None:
        raise FileNotFoundError('Java 11+ with the jdk.compiler module is required: ' + str(java_name))
    check = subprocess.run([java, '-version'], capture_output=True, text=True)
    version_text = check.stderr + check.stdout
    match = re.search(r'version\s+"(\d+)(?:\.(\d+))?', version_text)
    major = int(match.group(2) or 0) if match and match.group(1) == '1' else int(match.group(1)) if match else 0
    if check.returncode or major < 11:
        raise RuntimeError('Require Java 11+; detected: ' + version_text.strip())
    cache = Path(getattr(args, 'imagej_cache_dir', Path.home()/'.cache/descort/imagej')).expanduser().resolve()
    jar = _asset(getattr(args, 'imagej_jar', None), cache, 'ij-1.54p.jar')
    lut = _asset(getattr(args, 'orange_hot_lut', None), cache, 'Orange_Hot.lut')
    source = Path(__file__).resolve().parent/'assets/FijiCompositeMaxBatch.java'
    if not source.is_file():
        raise FileNotFoundError('ImageJ rendering helper is missing: ' + str(source))
    source_hash, jar_hash, lut_hash = _sha256(source), _sha256(jar), _sha256(lut)
    classes = cache/'classes'/(source_hash[:16] + '_' + jar_hash[:12])
    classes.mkdir(parents=True, exist_ok=True)
    if not (classes/'FijiCompositeMaxBatch.class').is_file():
        command = [java, '--add-modules', 'jdk.compiler', '-m', 'jdk.compiler/com.sun.tools.javac.Main',
                   '-classpath', str(jar), '-d', str(classes), str(source)]
        compiled = subprocess.run(command, capture_output=True, text=True)
        if compiled.returncode:
            raise RuntimeError('Cannot compile ImageJ helper. Use Java 11+ with jdk.compiler.\n' + compiled.stdout + compiled.stderr)
    return dict(java=java, java_version=version_text.strip(), jar=str(jar), lut=str(lut),
                classes=str(classes), imagej_jar_sha256=jar_hash, orange_hot_lut_sha256=lut_hash,
                helper_sha256=source_hash, engine='ImageJ 1.54p from official Fiji update site',
                note='Genuine ImageJ Java API in headless mode; no Fiji GUI is launched.')


def render_composite_max(channel_paths, folder, time_tag, args):
    """Render the downloaded field; no percentile stretch or RGB post-normalization."""
    runtime = getattr(args, '_imagej_runtime', None)
    if runtime is None:
        runtime = prepare_imagej(args)
        args._imagej_runtime = runtime
    paths = [Path(channel_paths[channel]).resolve() for channel in FIJI_CHANNELS]
    prefixes = set()
    for channel, path in zip(FIJI_CHANNELS, paths):
        match = re.match(r'(.+)-ch([1-8])(?:sk|[_.-])', path.name, flags=re.I)
        if not match or int(match.group(2)) != FIJI_DISPLAY[channel]['channel_number']:
            raise ValueError('Raw channel/file mapping mismatch: {} -> {}'.format(channel, path))
        prefixes.add(match.group(1))
    if len(prefixes) != 1:
        raise ValueError('The five TIFFs do not belong to the same field')
    folder = Path(folder).resolve()
    filename = 'merged_rgb_' + time_tag + '.png'
    from tempfile import TemporaryDirectory
    from PIL import Image
    import os
    # Java's render plan, validation JSON and log are diagnostics, not image
    # assets. Keep them in scratch storage and export only validated images.
    with TemporaryDirectory(prefix='descort_imagej_checks_') as temporary:
        scratch = Path(temporary)
        plan = scratch/'imagej_render_plan.tsv'
        values = [folder.name, str(scratch), filename] + [str(path) for path in paths]
        if any(any(char in value for char in '\t\n\r') for value in values):
            raise ValueError('Tabs/newlines are not supported in image paths')
        plan.write_text('field_id\toutput_directory\toutput_filename\tMito_ch1\tAGP_ch2\tRNA_ch3\tER_ch4\tDNA_ch5\n' +
                        '\t'.join(values) + '\n', encoding='utf-8')
        command = [runtime['java'], '-Djava.awt.headless=true', '-cp',
                   os.pathsep.join([runtime['classes'], runtime['jar']]), 'FijiCompositeMaxBatch',
                   str(plan), runtime['lut'], 'true',
                   str(getattr(args, 'save_composite_tiff', False)).lower()]
        logfile_path = scratch/'imagej_render.log'
        with logfile_path.open('w') as logfile:
            result = subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('ImageJ Composite Max failed:\n' + logfile_path.read_text()[-6000:])
        validation = json.loads((scratch/'imagej_validation.json').read_text())
        if validation['rgb_max_mismatch_pixels'] != 0 or not validation['raw_pixels_unchanged']:
            raise RuntimeError('ImageJ output did not pass component-wise max validation')
        # ImageJ writes the RGB pixels; Pillow only attaches DPI metadata.
        for channel in FIJI_CHANNELS:
            original = scratch/(channel + '_color.png')
            target = folder/(channel + '_color_' + time_tag + '.png')
            with Image.open(original) as image:
                image.load()
                colored = image.copy()
            colored.save(target, dpi=(args.dpi, args.dpi))
        with Image.open(scratch/filename) as image:
            image.load()
            if image.mode != 'RGB' or image.size != (validation['width'], validation['height']):
                raise ValueError('Unexpected ImageJ RGB output mode/dimensions')
            merged = image.copy()
        merged.save(folder/filename, dpi=(args.dpi, args.dpi))
        if getattr(args, 'save_composite_tiff', False):
            shutil.move(str(scratch/'composite_16bit.tif'), str(folder/'composite_16bit.tif'))
    return dict(runtime=runtime, validation=validation, display_ranges=FIJI_DISPLAY,
                merge='Composite Max: per-component maximum of all five ImageJ-colored channels',
                percentile_stretch=False, channel_averaging=False, global_normalization=False,
                all_channels_active=True)
