# Real Amharic document sources

Researched 2026-12-15. Goal: public, non-personal Amharic pages for (a) a real-page test set of 100 to 500 pages and (b) printed-text fine-tuning, without partner documents.

Samples checked by hand are in `data_samples/`, which git ignores. That is 9 PDFs and 1 text file, 18 MB. "Checked" below means I opened the file and ran `pdffonts`, `pdfimages` and `pdftotext` on it. "Reported" means a web page or search result says so and I did not confirm it.

## 1. Copyright: can we train on Ethiopian laws?

**Yes, for official texts.** The Copyright and Neighbouring Rights Protection Proclamation No. 410/2004 (Federal Negarit Gazeta, 10th Year No. 55, 19 July 2004), Article 5, "Subject matter not protected", reads:

> Notwithstanding the provisions of Articles 2, 3 and 4 of this Proclamation the following matters shall not be protected; … b) Any official text of a legislative, administrative or of legal nature, as well as official translations thereof.

Source: the gazette scan on [WIPO Lex, record 5306](https://www.wipo.int/wipolex/en/legislation/details/5306), file `et001en.pdf`, page 3, copy in `data_samples/wipo_410/`. The quote comes from that scan's text layer, with OCR typos fixed.

The **amendment, Proclamation No. 872/2014** ([WIPO Lex 17814](https://www.wipo.int/wipolex/en/legislation/details/17814), Federal Negarit Gazeta 21st Year No. 20), changes Articles 2, 6, 9, 20, 28, 30, 34, 42, 43 and 90. It **does not change Article 5**. I checked this by listing every "Article N of the Proclamation" reference in its English text.

**Term of protection**, needed for books: Article 20(1) as replaced by 872/2014 gives the author's life plus **50 years, counted from 1 January after the author's death**. A book is free only if its author died in 1975 or earlier; an author who died in 1975 was protected until the end of 2025.

What Article 5(b) does **not** cover:

- **Private compilations, headnotes, indexes and commentary.** Abyssinialaw, chilot.me and lawethiopia add watermarks and claim "All rights reserved". Take the law text from official hosts: fjli.gov.et, the Negarit Gazeta itself, or the WIPO and FAOLEX copies of the gazette.
- **Unofficial translations, and Wikisource's own typing.** The constitution text on Wikisource is the public-domain constitution, so its content is free. Wikisource's CC BY-SA licence covers only its formatting. Use it as labels, keep attribution, and do not redistribute it as our own work.
- **Court decisions.** "Legal nature" very likely covers official judgments, but no source says so explicitly. The real problem with them is personal data (see below), not copyright.
- This reading is mine, not legal advice. The wording is clear, but have Ethiopian counsel sign one paragraph before commercial launch.

**Personal data (separate issue):** the Personal Data Protection Proclamation No. 1321/2024 took effect in July 2024. Commentators ([DigitalPolicyAlert](https://digitalpolicyalert.org/change/12100-data-localisation-requirements-in-personal-data-protection-proclamation-proclamation-no-13212024), [CIPIT](https://cipit.strathmore.edu/?p=4868)) describe a local-storage requirement for personal data collected in Ethiopia; I did not read the statute. Laws, codes and blank forms contain no personal data, so we can process them on the vast.ai box. Court decisions name people, so keep them out.

## 2. Ranked sources

Format: **scan** = image-only PDF (any text layer is OCR junk), **digital-U** = born-digital PDF with real Unicode text, **digital-L** = born-digital PDF whose Amharic is in a legacy 8-bit font (VG2 Main, Power Geez). digital-L text extracts as garbage such as `ywNjL ?G` and needs a font-table converter.

| # | Source | What it is | Format (checked?) | Pages | Matching Unicode text | Licence / basis | Personal data |
|---|---|---|---|---|---|---|---|
| 1 | **FDRE Constitution**: scan [WIPO Lex 7438](https://www.wipo.int/wipolex/en/legislation/details/7438) `et007am.pdf`; text on [Wikisource](https://wikisource.org/wiki/የኢትዮጵያ_ፌዴራላዊ_ዲሞክራሲያዊ_ሪፐብሊክ_ሕገ_መንግሥት) | Negarit Gazeta 1995. Two columns per page, Amharic and English. Ge'ez numerals, underlined headings | Scan, 1-bit, **144 dpi** (checked: low, but readable) | 38 bilingual pages, about 38 Amharic column-pages | **Yes.** Wikisource has all 106 articles, 129 KB (checked). It matches the scan almost word for word; normalise Arabic↔Ge'ez numerals and `፡፡`↔`።`. Wikisource gives "1987" as the year; that is the Ethiopian-calendar year, so the text is the 1995 constitution. | Art. 5(b) | None |
| 2 | **Recent federal proclamations, born-digital** (about 2010 onward). Host: [fjli.gov.et National Laws Center](https://fjli.gov.et/Tedocs/nb.php) (use no `www`; its TLS certificate is broken). Sample: Budget Proclamation 1275/2022 | Official gazette layout: bilingual columns, mastheads, tables (budget schedules) | **digital-U** (checked). The body is in *Visual Geez Unicode*; only the masthead uses legacy *VG2000*. 4,500 Ethiopic characters against 135 junk characters | 375 federal proclamations listed; I estimate 3,000+ pages, since 1990 E.C. also includes older scans | **Yes, built in.** Rendering each page with `pdftotext -bbox` gives exact line text and boxes. These pages are **rendered, not scanned**. | Art. 5(b) | None |
| 3 | **Imperial-era Amharic codes**: [fjli.gov.et/Tedocs/codes.php](https://fjli.gov.et/Tedocs/codes.php) `CA/a1–a8.pdf` (Civil Code 26 MB, Criminal Procedure 4 MB, Penal, Commercial, Civil Procedure, Revised Family Code, FDRE Criminal Code 2004, and others) | 1957 to 1965 codes in **old letterpress with `፡` word separators**, a print style our model has never seen. Also the 2004 Criminal Code | a2 Criminal Procedure: **scan, 300 dpi 1-bit**, 128 pages (checked). a7 Criminal Code 2004: **digital-L**, VG2 Main, 342 pages (checked) | About 2,000 to 3,000 pages across the 8 files (from file sizes) | Old codes: no; needs typing or model pre-labels plus correction. a7: yes, **once a VG2 Main → Unicode table exists** (a fixed 8-bit map, about 250 glyphs) | Art. 5(b) | None |
| 4 | **Federal Negarit Gazeta scans**: [FAOLEX](https://faolex.fao.org) `docs/pdf/eth*.pdf`, WIPO Lex (Ethiopia country page; IP laws only, e.g. records 5306 and 17814), plus the older items on fjli | Real scans, 1995 to 2019. Bilingual columns, seals, page furniture, varying print quality | **Scan, 300 dpi 1-bit** (checked eth95537, Proc. 402/2004) with Adobe OCR text that is junk for Amharic | FAOLEX reportedly holds hundreds of Ethiopian issues (not counted). Each is 2 to 40 pages | Usually no. Some laws exist both as an old scan and as a later born-digital consolidated copy, which could be paired | Art. 5(b) | None |
| 5 | **Regional laws**: fjli.gov.et `am.php` (Amhara Zikre Hig, 103), `dere.php` (Dire Dawa, 57), `addis.php` (7). Oromia (65) is mostly Afaan Oromo | Regional gazettes | Not checked. Mixed, likely | About 1,000+ pages (estimate) | Unknown | Art. 5(b) | None |
| 6 | **Geʾez Frontier Foundation e-books** ([github.com/geezorg/ebooks](https://github.com/geezorg/ebooks)) paired with [Internet Archive `booksbylanguage_amharic`](https://archive.org/details/booksbylanguage_amharic) | Typed Unicode text of mid-20th-century books (`amharic/` has history, literature, religious, poetry, children's and other folders; history alone has 28 books). IA has page scans of some of the same books (191 items) | Text: plain Unicode. IA: image scans; recent items have Tesseract 5 `amh` hOCR | Tens of thousands of pages of text. Paired pages depend on matching | **Yes, where a book is in both** (typed, not proofread: use fuzzy alignment) | Text CC BY-SA 4.0 (repo `LICENSE.md`, checked). The **book itself** is free only if the author died ≤1975. Example: Yilma Deresa's 1950 history is in both, but he died in 1979, so it is **protected until the end of 2029** | None |
| 7 | **Internet Archive public-domain scans** with no text, e.g. `zekreNeger` (Mahteme Selassie, 1954, 1,021 pages; author died 1969, so free) | Old typefaces, tables, photos, mixed quality | Scan; Tesseract 5 hOCR (checked metadata) | Hundreds to thousands of pages | No. Use as test pages, or pre-label and correct | Check each author's death year. Uploader-added "Public Domain Mark" flags are not reliable | Low (memoirs) |
| 8 | **Federal Supreme Court cassation volumes 1–26**: [fjli.gov.et/Tedocs/seber.php](https://fjli.gov.et/Tedocs/seber.php) | Decisions; tables of contents with tables | Vol. 16: **digital-U** (checked; 447 pages, 390k Ethiopic characters, 57 junk). Older volumes not checked | About 26 × 400 to 500 pages ≈ 10,000+ | Yes (text layer) | Art. 5(b), probably | **HIGH.** Judges and parties are named (vol. 16: 1,450 "አመልካች", 1,247 "ተጠሪ"), including in criminal and family cases. **Do not use** without redaction on Ethiopian hardware |
| 9 | **Constitutional Assembly minutes, vols 1–6**: fjli.gov.et `min/1–6.pdf` (vol. 1 is 59 MB) | 1994 proceedings | Not checked. Probably typescript scans | Large | No | Art. 5(b) arguably (official proceedings) | Medium: named public delegates speaking in public. Low risk, but use only for testing |
| 10 | **NEBE blank forms and directives**: [nebe.org.et forms-guidelines](https://nebe.org.et/index.php/am/forms-guidelines) (reported) | About 30 Amharic forms: candidate registration, accreditation and others. Some are DOCX | PDF/DOCX (reported) | About 100 | Yes for DOCX | Administrative texts, Art. 5(b) | Blank forms: none. **Skip** results and candidate lists |
| 11 | **African Storybook (Amharic)**: [global-asp/asp-source `am/`](https://github.com/global-asp/asp-source/tree/master/am); **StoryWeaver Amharic** (110 books, reported) | Children's books | Markdown text and generated PDFs; StoryWeaver PDF/ePub | About 17 stories (ASP) + 110 (SW), each 10–20 pages | Yes | ASP: 13 are CC BY, **4 are CC BY-NC (drop)**. StoryWeaver: CC BY 4.0 (platform statement) | None |
| 12 | **GLOCR** ([github.com/fgaim/glocr](https://github.com/fgaim/glocr)), *Tigrinya* | Real Haddas Ertra newspaper lines and **506 full scanned pages with text**. Same Ge'ez script, different language | Line and page images with text | 506 pages, about 660k line pairs (reported) | Yes | CC BY-SA 4.0 (reported; the GitHub API shows no licence file) | Low (news) |

### Existing labelled Ethiopic datasets (not yet in our plan)

- **No public Amharic page-level dataset with full transcriptions exists**, as far as I could find. Fidel, ADOCR and AHCR are all line or character level.
- [HHD-Ethiopic](https://huggingface.co/datasets/OCR-Ethiopic/HHD-Ethiopic): historical handwritten Amharic and Ge'ez lines, CC BY 4.0 (reported). Useful only for handwriting.
- [HUST-ASTD](https://dk-liang.github.io/HUST-ASTD): Amharic scene text, 2,200 real photos and synthetic data. **No licence stated**; ask the authors.
- [Abyssinica Synth](https://huggingface.co/datasets/johnlockejrr/abyssinica-synth): synthetic manuscript-style lines, gated. Text licence is unclear for commercial use.
- EDIDB (Assabie and Bigun, 2006): scanned Amharic book and newspaper pages. The link may be dead and the labels are unverified.

### Excluded

- **1962 Amharic Bible** (eBible `amh`): © United Bible Societies; commercial use needs the Bible Society of Ethiopia's written permission.
- **Newspapers** (Reporter, Addis Zemen / press.et): all rights reserved and full of names. Internal evaluation only, if at all.
- **WHO / UN leaflets** (CC BY-NC-SA) and **EAP manuscripts** (non-commercial): NC licences.
- **AAU and other university theses**: no open licence; personal data in acknowledgements and surveys.
- Third-party scans of tax or immigration forms (Scribd, pdfFiller): not official sources.

## 3. Recommendation

Start with these three. Together they give about 500 test pages and several thousand fine-tune pages with no personal data and a clear legal basis.

1. **Constitution scan + Wikisource text (≈38 pages): the first real-page test set with ground truth.**
   1. Crop the Amharic column from each WIPO page.
   2. Run our detector, then align the detected lines to the Wikisource text with an edit-distance DP over the article sequence. Normalise numerals and punctuation first; the scan uses Ge'ez numerals and `፡፡`.
   3. Hand-check the alignment. The page is 144 dpi, which is low; that makes it a useful "bad scan" bucket.
   4. The House of Peoples' Representatives probably also sells a clean printed copy. **Scanning it ourselves at 300 dpi** gives a second, clean version against the same text.
2. **Born-digital proclamations from fjli.gov.et (digital-U): the bulk fine-tune source, labelled for free.**
   1. Keep only PDFs whose Amharic fonts are Unicode CID fonts (`pdffonts` shows `uni yes` with Visual Geez Unicode, Power Geez Unicode1 or Nyala).
   2. Render pages at 200 to 300 dpi and take line text and boxes from `pdftotext -bbox-layout`. Drop the legacy-font mastheads.
   3. Yield: probably 2,000+ bilingual pages, about 30k to 60k Amharic lines, with real gazette fonts, tables and layout.
   4. These are not camera or scanner images. For realism, **print and scan 200 to 300 of them** (office printer, then scanner and phone camera). That gives real-capture pages with exact labels; this is the best cheap route to the "partner scans" test bucket without partner data.
   5. Freeze the test pages by proclamation number before training.
3. **Old letterpress codes and gazette scans (fjli `CA/*.pdf`, FAOLEX): the hard test set and the pre-label-and-correct queue.**
   1. Take about 100 to 150 pages: Criminal Procedure Code 1961 and Civil Code 1960 (`፡` separators, old type), plus FAOLEX gazette scans (seals, two columns).
   2. Label them with the plan's existing loop: pre-label with the current model, correct in PPOCRLabel. Lowest-confidence lines first.
   3. Later, a **VG2 Main / Power Geez → Unicode converter** (one 8-bit table per font) would turn the 342-page 2004 Criminal Code and other digital-L PDFs into more free labels. The same converter is needed for partner documents typed in those fonts.

Later: match geezorg's typed books against IA scans, keeping only authors who died in or before 1975. That gives older typefaces and book layouts. GLOCR's Tigrinya pages can serve as an extra detection and layout check.

Avoid: cassation decisions and the Constitutional Assembly minutes for training (named people); newspapers, the 1962 Bible, WHO and NC material (licence).
