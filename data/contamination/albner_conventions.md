# AlbNER labeling conventions

Derived from the train and dev splits only (600 sentences, 1,179 entities). The test split
was not consulted. Numbers in brackets are counts in those 600 sentences.

This sheet describes the conventions AlbNER follows in practice. The AlbNER paper gives no
rules beyond the CoNLL-2003 category list.

## General

- One tag per token, BIO, no nesting. Punctuation is never inside a span [0 of 1,179].
- Inflected forms are tagged as they appear (`Korçës`, `Plavës`).
- Linking articles inside a name (`i`, `e`, `të`, `së`) are inside the span
  (`Bregdeti i Adriatikut`, `Lidhjes së Prizrenit`).

| | entities | one token | lowercase first letter |
|---|---|---|---|
| PER | 329 | 156 | 0 |
| LOC | 408 | 326 | 42 |
| ORG | 136 | 19 | 43 |
| MISC | 306 | 177 | 212 |

## PER

- Titles that follow the name are inside the span. `pasha`, `pashë` [10], `beu`, `bej` [7].
- Religious and honorific words before the name are inside. `Haxhi` [8], `Nënë` [5],
  `Papa` [2], `Dom` [1], `Shën` [1].
- Secular titles before the name are outside. `mbreti [Olav Tryggvason]`.
- A nationality before a name is a separate MISC span. `kinez` + `Mao Ce Duni`,
  `grek` + `Herodoti`.

## LOC

- The generic noun is inside the span for administrative units and natural features.
  `vilajet` [7 inside, 0 outside], `sanxhak` [4, 0], `lum` [3, 0], `krahinë` [4, 1],
  `gji` and `gadishull` [all inside]. Examples: `vilajetit të Kosovës`, `lumit Nil`,
  `detit Adriatik`.
- `fshat` and `qytet` are outside. `fshatin [X]`, `qytetin [Kuçoves]` [0 inside, 10 outside].
- Specific buildings and sites are LOC. `xhamisë Ortaj`, `kishën e Shën Mërisë`,
  `varrezat e Erenkojit`.
- Modern states under their full name are LOC. `Shtetet e Bashkuara të Amerikës`,
  `Bashkimi Sovjetik`, `Mbretëria e Norvegjisë`.

## ORG

- The longest category. Most spans are 2 to 4 tokens, up to 10.
- A generic noun plus an adjective counts as a name. `qeverinë xhonturke`,
  `ushtrinë osmane`, `kishën katolike`, `komunitetit shqiptar`.
- Schools and universities are ORG, not LOC. `Universitetin e Tiranës`,
  `gjimnazin e Gjirokastrës` [7 ORG, 0 LOC].
- `Lidhja` names are ORG [24].
- A bare generic noun referring back to a known body is sometimes tagged.
  `partisë`, `famullinë`, `medresenë`.

## MISC

Two thirds of MISC is lowercase [212 of 306]. This is the category where his practice
goes furthest beyond the CoNLL list.

- Nationality and language words are MISC regardless of case. Words starting with
  `shqiptar` are MISC 60 times and untagged 4 times. `shqipe`, `osman`, `grek`, `serb`,
  `anglishtja` follow the same pattern.
- When such a word is part of an organisation name it is inside the ORG span
  [`shqiptar` 17 times, `osman` 5].
- Historical polities are MISC. `Perandorisë Osmane` [9], `Republikës së Shqipërisë`,
  `principatave arbërore`.
- Wars, battles and revolutions are MISC. `Luftës së Dytë Botërore`, `Luftën e Spanjës`.
- Awards and honorary titles are MISC. `Çmimin Nobel`, `Hero i Popullit`.
- Centuries are usually MISC [10 of 15]. Years and months are not tagged
  [`viti` and `vitit` 51 untagged, 3 tagged; months about 100 untagged, 2 tagged].
- Abstract political notions are often MISC. `lëvizjes kombëtare` [7 of 9],
  `çështjes kombëtare` [4 of 5], `Regjimi komunist`, `formacion shtetëror autonom`.

## Where he is inconsistent

| item | how it was tagged |
|---|---|
| `Kongres` names | ORG 3, MISC 3 |
| `Kuvend` names | ORG 4, MISC 2 |
| `qeverisë`, `qeverinë` | ORG 6, untagged 5 |
| centuries | MISC 10, untagged 5 |
| states and polities | LOC for modern states, MISC for historical ones |
| titles before a name | `sulltan` MISC, `mbreti` untagged |
| `komunist` words | MISC 5, inside ORG 3 |

Probable slips: `mulliri`, `shehër` and `kosovarë` tagged LOC; `Korçë` and `Naimi` left
untagged once each; `Haxhi Zekës` split into two PER spans; one I- tag with no B- before it.

## Decisions to make before labeling

1. Whether to follow his practice or the CoNLL list where they differ. The main cases are
   abstract political notions and bare generic nouns.
2. Historical polities as MISC (his majority) or LOC.
3. `Kongres` and `Kuvend` as an event (MISC) or a body (ORG).
4. Centuries tagged or not.

Suggested approach: follow his majority practice, so that disagreement measures how hard
the task is and not a difference in rules. Keep a note of each case where you would have
chosen differently, since that list is a result in its own right.

## Caveats

Counts come from prefix matching on word forms, so a few include unrelated words. The
sheet was compiled without native knowledge of Albanian. Check the examples before relying
on them.
