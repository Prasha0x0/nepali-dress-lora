// The words that scripts put on the page. All of them are in strings.json.
import strings from './strings.json';

export { strings };

/** Puts values into the {places} of a text. */
export const put = (text: string, values: Record<string, string | number>): string =>
  text.replace(/\{(\w+)\}/g, (all, key: string) => String(values[key] ?? all));
