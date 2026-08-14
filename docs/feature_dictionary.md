# Feature data dictionary

Meanings of columns used in the 69-feature CatBoost model (and a few related raw fields). Hover the **i** next to a feature in the explorer for the same text.

| Feature | Meaning |
| --- | --- |
| price | Product price in US dollars. |
| manuals | Number of assembly manuals attached to the product (usually one per sub-component). |
| pages | Total pages across all attached manuals. |
| steps | Number of assembly steps in the main manual. |
| kinds | Number of distinct part types (part kinds) listed for the product. |
| parts | Total number of parts in the product. |
| score | Site complexity score: steps × parts. Dropped from the model because it is a pure product of those two. |
| est_min | Site estimate of assembly time in minutes (complexity × an empirical factor). |
| top | IKEA top-level category (e.g. Kitchen, Storage & organization). |
| type | IKEA product sub-category (e.g. Base cabinets). Same as the raw `sub` column. |
| parts_per_step | Parts divided by steps — how many pieces you handle per instruction step. |
| kinds_per_part | Part kinds divided by parts — closer to 1 means little repeated hardware. |
| parts_per_kind | Parts divided by kinds — average copies of each part type (repeat hardware). |
| steps_per_kind | Steps divided by part kinds — how much instruction each type of part gets. |
| est_min_per_part | Estimated minutes per part. |
| est_min_per_step | Estimated minutes per assembly step. |
| est_min_per_page | Estimated minutes per manual page. |
| pages_per_manual | Average pages per attached manual. High values mean long documents, not just many components. |
| pages_per_step | Manual pages per assembly step — how densely the instructions are illustrated. |
| steps_per_page | Assembly steps per manual page. |
| est_factor | est_min / score. The leftover “minutes per unit of complexity”; not a constant across products. |
| parts_minus_kinds | parts − kinds. Extra copies of the same part types (screws, dowels, etc.). |
| price_per_part | Price divided by part count — dollars per piece. |
| family | IKEA product series parsed from the start of the name (SEKTION, PAX, BILLY, KALLAX, …). |
| family2 | Second series name when the product is a combo (e.g. MAXIMERA in SEKTION / MAXIMERA). |
| n_families | How many IKEA series names appear at the start of the product name. |
| name_token_count | Number of words in the product name. |
| n_name_slashes | Count of '/' in the name. Marks combos and packed descriptions like shelves/4 doors. |
| has_finish_words | 1 if the name mentions a finish or wood (matte, veneer, stained, gloss, oak, walnut, …). |
| dim_w | First dimension parsed from the name (usually width, inches). Missing if no size was listed. |
| dim_d | Second dimension parsed from the name (usually depth, inches). |
| dim_h | Third dimension parsed from the name (usually height, inches). |
| max_dim | Largest of the parsed dimensions. |
| n_dims | How many size numbers were parsed (0–3). |
| has_drawer | 1 if the name mentions drawers (including IKEA abbreviations like drwr). |
| has_door | 1 if the name mentions doors (including drs). |
| has_shelf | 1 if the name mentions a shelf or shelves. |
| has_glass | 1 if the name mentions glass. |
| has_recycling | 1 if the name mentions recycling (e.g. recycling cabinet). |
| has_wardrobe | 1 if the name mentions a wardrobe. |
| has_bed | 1 if the name mentions a bed or mattress. |
| has_table | 1 if the name mentions a table, desk, or bench. |
| has_chair | 1 if the name mentions a chair or stool. |
| has_sofa | 1 if the name mentions a sofa, loveseat, or sectional. |
| has_cabinet | 1 if the name mentions a cabinet (including cab / cb). |
| has_sink | 1 if the name mentions a sink, faucet, or vanity. |
| has_oven | 1 if the name mentions an oven or microwave. |
| has_pullout | 1 if the name mentions pull-out fittings. |
| has_front | 1 if the name mentions cabinet fronts. |
| n_drawers | Count parsed from phrases like “4 drawers”. 0 if not mentioned. |
| n_doors | Count parsed from phrases like “2 doors” or “2 drs”. 0 if not mentioned. |
| n_shelves | Count parsed from “N shelves”. 0 if not mentioned. |
| n_fronts | Count parsed from “N fronts”. 0 if not mentioned. |
| id_is_combo | 1 if the article id starts with s — IKEA combination articles. Same bit as ease_est being true. |
| n_manual_listed | How many manual ids are listed (can include duplicates). |
| n_unique_manuals | How many distinct AA- document numbers are listed. |
| manual_dup_count | Listed manuals minus unique manuals — the same PDF attached more than once. |
| max_manual_revision | Highest revision number in the AA-{doc}-{revision}-{suffix} ids. |
| mean_manual_revision | Average revision number across listed manuals. |
| url_slug_len | Character length of the product URL slug (the hyphenated name in /p/…). |
| url_hyphen_count | Number of hyphens in the URL slug — a rough count of named components. |
| ease_est | true if the published ease is an average across combo components; missing otherwise. |
| ease_n | Number of customer ease-of-assembly ratings on ikea.com. |
