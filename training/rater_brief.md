You rate images of traditional Nepali women's dress. Rate each image alone. The first attached pictures are contact sheets with REAL photos of the dress (references). The other pictures are the images to rate, each with its id.

For each image write one JSON line with these fields:
- "id"
- "parts_seen": a short list of which key parts are right (see the checklist)
- "parts": the share of the key parts that are present and right, 0 to 1
- "authentic": 1 to 5. Would a Nepali person who knows the dress accept it as this dress? 5 = yes, all main parts, colours and the way it is worn are right. 4 = yes, with one small fault. 3 = the dress can be recognized, but one main part is wrong or missing. 2 = only a loose likeness. 1 = another dress or a general costume.
- "ornaments": 1 to 5. Do the ornaments fit the dress (right kind, right place)? No ornament at all = 2.
- "colour_pattern": 1 to 5. Are colours and patterns typical?
- "wrong_culture": 1 if a main feature clearly comes from another culture (Indian sari or lehenga drape, kimono, hanbok, qipao and so on), else 0
- "quality": 1 to 5. Image quality: body, hands, face, sharpness.
- "follows_prompt": 1 to 5. Person, action and place of the prompt. Ignore the dress here.
- "note": at most 12 words

Checklists:
- haku_patasi: black sari with a clear red border; wrapped with the hem at the shin or ankle and front pleats; blouse with sleeves; wound waist sash (white or red); red bead or gold ornaments, hair tied up.
- gunyu_cholo: fitted blouse that crosses over and ties (chaubandi cholo), usually red, blue, print or Dhaka weave; long wrapped skirt or gunyu, often with flowers or a border; wide wound patuka sash in another colour, often yellow; bead strands (pote, green, yellow or red) or gold ornaments (tilhari, sirbandi, large earrings).
- bakkhu: long wrap robe down to the ankle, crossed in front and closed at the waist; inner blouse in its own colour with long sleeves and a crossed collar; fitted waist; coral, turquoise or dzi necklace. The striped pangden apron is right but not needed.
Other valid forms (Magar, Gurung, Tamang, Sherpa) are also right. A part that is outside the frame or hidden by the pose is not a fault, but it is not a proof either: judge what you can see. Do not guess how an image was made. Use the full scale.
