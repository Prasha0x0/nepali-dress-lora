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
    place: 'A Kathmandu Valley courtyard',
    time: 'Dusk',
    intro: 'Haku means black. This handwoven black sari has a red border. The pleats fall down the front, and the hem reaches the shin.',
    facts: {
      wornBy: 'Newar women.',
      marks: 'A white or red sash wraps around the waist, and a shawl rests over the sari. Look for the red edge along the black pleats.',
      confusedWith: 'The front pleats are part of the sari. In Gunyu Cholo, the wrap skirt is a separate garment.',
    },
    pattern: 'haku',
    tour: ['patasi', 'ga', 'tayo'],
  },
  'gunyu-cholo': {
    en: 'Gunyu Cholo',
    ne: 'गुन्यु चोलो',
    roman: 'gunyu colo',
    community: 'Hill communities',
    place: 'The terraced hills',
    time: 'A clear morning',
    intro: 'The gunyu is the wrap skirt, and the cholo is the fitted blouse that ties at the front or side. The wearer wraps a wide sash called a patuka around the waist.',
    facts: {
      wornBy: 'Women in Nepal’s hill communities wear Gunyu Cholo. Girls also receive a set in a coming-of-age ceremony.',
      marks: 'Here the sash is bright yellow and strands of beads hang over the blouse. Yellow was the most common sash color named in the captions, appearing in 13 of 49.',
      confusedWith: 'Some sources call the gunyu a sari, though most reference photos show a skirt. The black sari with a red border is Haku Patasi.',
    },
    pattern: 'gunyu',
    tour: ['cholo', 'patuka', 'tilhari'],
  },
  bakkhu: {
    en: 'Bakkhu',
    ne: 'बख्खु',
    roman: 'bakkhu',
    community: 'High valley communities',
    place: 'A snowy high valley',
    time: 'Blue evening light',
    intro: 'The long robe crosses in front and ties at the waist. This sleeveless version is called an angi. The sleeves you see belong to the blouse underneath.',
    facts: {
      wornBy: 'Sherpa, Tamang and Tibetan-origin women in the high valleys wear versions of this robe.',
      marks: 'Look for the crossed collar and the tie at the waist. Married women may wear a separate front apron with narrow horizontal stripes.',
      confusedWith: 'The fastenings help distinguish a bakkhu from a Bhutanese kira. The bakkhu ties at the waist, while two brooches fasten the kira at the shoulders.',
    },
    pattern: 'bakkhu',
    tour: ['robe_top', 'pangden', 'ghau'],
  },
} as const satisfies Record<DressId, DressLabel>;
