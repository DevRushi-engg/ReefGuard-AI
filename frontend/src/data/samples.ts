export interface SampleImageItem {
  id: string;
  title: string;
  subtitle: string;
  url: string;
  filename: string;
  license: string;
  sourceLabel: string;
  originNote: string;
  supportsSegmentation: boolean;
}

export const BUILTIN_SAMPLE_IMAGES: SampleImageItem[] = [
  {
    id: 'noaa-healthy-coral',
    title: 'Healthy Hard Coral Patch',
    subtitle: '224×224 benthic patch (FFS-B013_2019_15_1024)',
    url: '/samples/noaa-healthy-coral.png',
    filename: 'noaa-healthy-coral.png',
    license: 'Public Domain (NOAA Open Data)',
    sourceLabel: 'NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset (test split)',
    originNote: 'Hawaiian Archipelago benthic survey (2014–2019). Exact capture date/coords not assigned.',
    supportsSegmentation: false,
  },
  {
    id: 'noaa-bleached-coral',
    title: 'Bleached Hard Coral Patch',
    subtitle: '224×224 benthic patch (MAI-B2482_2019_26_15886)',
    url: '/samples/noaa-bleached-coral.png',
    filename: 'noaa-bleached-coral.png',
    license: 'Public Domain (NOAA Open Data)',
    sourceLabel: 'NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset (test split)',
    originNote: 'Hawaiian Archipelago benthic survey (2014–2019). Exact capture date/coords not assigned.',
    supportsSegmentation: false,
  },
  {
    id: 'coralscapes-reef-scene',
    title: 'Wide Reef Transect Scene',
    subtitle: '1024×512 multi-colony reef scene (site23)',
    url: '/samples/coralscapes-reef-scene.png',
    filename: 'coralscapes-reef-scene.png',
    license: 'Apache-2.0',
    sourceLabel: 'EPFL-ECEO/coralscapes_demo',
    originNote: 'Reference reef scene for ROI selection and optional SegFormer segmentation.',
    supportsSegmentation: true,
  },
];
