import { dresses, type DressId } from './dresses';
import { round, text, verdict } from './final';
import { training, trainingSet, v1 } from './results';
import round2 from './round2.json';
import translator from './translator.json';
import observations from './round1-notes.json';
import words from './talk-lab-text.json';

/** The ground of a slide. */
export type Tone = 'paper' | 'linen' | 'night' | 'studio' | 'pine' | 'brick' | 'painting';
export type Band = 'haku' | 'gunyu' | 'bakkhu' | 'dhaka';

type Topic =
  | 'opening' | 'dress' | 'data' | 'training' | 'reader' | 'description'
  | 'design' | 'first-result' | 'second-result' | 'translation' | 'sequence'
  | 'limits' | 'next' | 'try';

export interface TalkSlide {
  topic: Topic;
  title: string;
  section: string;
  band: Band;
  notes: string;
  tone: Tone;
  /** The side of the picture. */
  side?: 'left' | 'right';
  dress?: DressId;
}

function dressSlide(id: DressId, tone: Tone, side: 'left' | 'right', notes: string): TalkSlide {
  const dress = dresses[id];
  return {
    topic: 'dress', title: dress.en, section: dress.community,
    band: dress.pattern, dress: id, tone, side, notes,
  };
}

export const slides: readonly TalkSlide[] = [
  {
    topic: 'opening', tone: 'studio', title: 'Can an image model draw Nepali dress?',
    section: 'Nepali dress', band: 'haku',
    notes: 'Ask the audience to choose one detail they would check in a portrait. Come back to that detail when the scores appear. The painted places introduce the dresses. The portraits later in the talk are model outputs.',
  },
  dressSlide('haku-patasi', 'paper', 'left', 'Follow the red edge along the black cloth. The wearer folds the sari itself to make the pleats. A red necklace can give a picture the right colours even if the sari has a plain hem.'),
  dressSlide('gunyu-cholo', 'linen', 'right', 'Trace the fitted blouse to its ties, then find the wrap skirt beneath the wide patuka. The example uses a yellow sash. The reference photos show other sash colours too.'),
  dressSlide('bakkhu', 'night', 'left', 'In the sleeveless angi, the long sleeves belong to the blouse underneath. Some married women wear a striped pangden over the robe. Look for its edges. A robe can have stripes of its own.'),
  {
    topic: 'data', tone: 'paper', title: 'Which clothes could the model learn from?',
    section: 'Training photos', band: 'dhaka',
    notes: `The full Kaggle collection has ${trainingSet.kaggleImages} images and ${trainingSet.kaggleLabels} labels for clothing and ornaments. The slide shows selected labels from the processed training split. A label counts photos. It tells us little about how clearly each garment is visible.`,
  },
  {
    topic: 'training', tone: 'night', title: 'I trained a small adjustment to the model',
    section: 'Learning from photos', band: 'haku',
    notes: `I continued training a published Nepal LoRA. The first run adjusted attention in the part of the model that estimates noise. The text encoder stayed fixed. In a blind review, the new adapter beat the published one in ${v1.winsOverOriginal} of ${v1.pairs} pairs. The comparison with the base model was inconclusive.`,
  },
  {
    topic: 'reader', tone: 'linen', title: 'A Nepali reader spotted two wrong outfits',
    section: 'The early gallery', band: 'gunyu',
    notes: 'The reader judged the old README gallery. The scored v1/v2 comparison used different pictures. The opening gallery has no recorded AI dress scores. No Nepali reader has judged the klein pictures yet.',
  },
  {
    topic: 'description', tone: 'studio', title: 'Give the model something it can draw',
    section: 'Writing the garment description', band: 'bakkhu',
    notes: `I revised the training list to include ${round.photos} photos. I researched how the garments are worn, then tried descriptions on ${round.dev} development prompts. Those prompts stayed out of the final test. The wording on the slide illustrates the garment details.`,
  },
  {
    topic: 'design', tone: 'paper', title: 'How the AI raters judged the portraits without seeing the setup names',
    section: 'Round 1 · Design', band: 'dhaka',
    notes: `${text.paper_method[0]} ${text.paper_method[4]} A new adapter also had to pass a face check. v3 failed that check, so v2 stayed in the app as the lighter option.`,
  },
  {
    topic: 'first-result', tone: 'linen', title: 'Klein with the description scored highest',
    section: 'Round 1 · AI dress scores', band: 'dhaka',
    notes: `${verdict('klein_text')} Both Fast setups also had garment wording. Klein received a fuller description drawn from the same research as the checklist. The test compares complete setups.`,
  },
  {
    topic: 'second-result', tone: 'pine', title: 'The trained klein adapter fell short',
    section: 'Round 2 · Fresh pictures', band: 'bakkhu',
    notes: `${round2.paper[1]} ${round2.home[1]} Compare scores within each round. The pictures and rating sessions changed between rounds.`,
  },
  {
    topic: 'translation', tone: 'brick', title: 'What was grandmother doing at the window?',
    section: 'Translating the request', band: 'haku',
    notes: `${words.notes.translate_extra} ${translator.teaser} This measures how well the picture followed the request. In the GPU app, the translator writes Devanagari first and English next. A glossary protects garment names. You can inspect the English wording before judging the picture.`,
  },
  {
    topic: 'sequence', tone: 'night', title: 'Watch the red hem emerge',
    section: 'From noise to portrait', band: 'haku',
    notes: words.notes.hem,
  },
  {
    topic: 'limits', tone: 'paper', title: 'Where does the apron end?',
    section: 'Reading the result', band: 'bakkhu',
    notes: `${observations.limits[0]} A separate apron has edges you can trace against the robe. Follow them before looking at the score.`,
  },
  {
    topic: 'next', tone: 'linen', title: 'I would put the pictures back in readers’ hands',
    section: 'What I would do next', band: 'gunyu',
    notes: 'I would invite people who make or wear each dress to describe what they recognise, which details vary and where they disagree. I would keep those observations alongside the scores. A fixed description can make a model repeat just one version of an outfit.',
  },
  {
    topic: 'try', tone: 'painting', title: 'Try the same close look yourself',
    section: 'The cloth lab', band: 'dhaka',
    notes: `Start with a hidden setup in the lab. Ask everyone to explain one score they gave before revealing the ratings. To generate a new portrait, open the notebook and inspect the English prompt. Fast mode uses ${training.base} with the v2 adapter.`,
  },
];
