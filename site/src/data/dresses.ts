import type { DressId } from '../scene/types';

export type { DressId };

interface DressLabel {
  en: string;
  ne: string;
  roman: string;
  community: string;
  place: string;
  time: string;
  intro: string;
  facts: {
    wornBy: string;
    marks: string;
    confusedWith: string;
  };
  pattern: 'haku' | 'gunyu' | 'bakkhu';
  /** Three parts that the scroll shows from near. */
  tour: readonly string[];
}

export const dresses = {
  'haku-patasi': {
    en: 'Haku Patasi',
    ne: 'हाकु पटासी',
    roman: 'hāku paṭāsī',
    community: 'Newar',
    place: 'Kathmandu Valley courtyard',
    time: 'Dusk',
    intro: 'Haku means black. A red border follows the edge of the black handwoven sari. The front pleats fall to the shin.',
    facts: {
      wornBy: 'Newar women.',
      marks: 'Look for the red edge, a white or red waist sash, and a shawl.',
      confusedWith: 'Gunyu Cholo has a separate wrap skirt. Here the pleats belong to the sari.',
    },
    pattern: 'haku',
    tour: ['patasi', 'ga', 'tayo'],
  },
  'gunyu-cholo': {
    en: 'Gunyu Cholo',
    ne: 'गुन्यु चोलो',
    roman: 'gunyu colo',
    community: 'Hill communities',
    place: 'Terraced hills',
    time: 'Clear morning',
    intro: 'A woman wraps the gunyu around her waist and ties her cholo at the front or side. A wide sash called a patuka holds the layers at the waist.',
    facts: {
      wornBy: 'Women in hill communities wear this set. Girls also receive it at a coming-of-age ceremony.',
      marks: 'Look for a fitted blouse with ties, a wrap skirt, a wound sash and strands of beads. The sash is often bright yellow.',
      confusedWith: 'Haku Patasi has a black sari with a red border. Most photos show the gunyu as a skirt. Some sources call it a sari.',
    },
    pattern: 'gunyu',
    tour: ['cholo', 'patuka', 'tilhari'],
  },
  bakkhu: {
    en: 'Bakkhu',
    ne: 'बख्खु',
    roman: 'bakkhu',
    community: 'High valley communities',
    place: 'Snowy high valley',
    time: 'Blue hour',
    intro: 'The long robe crosses at the front and ties at the waist. A long-sleeved blouse shows beneath the sleeveless form, called an angi.',
    facts: {
      wornBy: 'Sherpa, Tamang and Tibetan-origin women in the high valleys wear forms of this robe.',
      marks: 'Follow the crossed collar to the fitted waist. Married women may wear a front apron with narrow horizontal stripes.',
      confusedWith: 'The Bhutanese kira fastens with two shoulder brooches. The bakkhu wraps and ties.',
    },
    pattern: 'bakkhu',
    tour: ['robe_top', 'pangden', 'ghau'],
  },
} as const satisfies Record<DressId, DressLabel>;
