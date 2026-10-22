#!/usr/bin/env python3
"""Assemble judge-labels.json (Label-Studio format) from the judge's verdicts.
Data (story/priors/query/clarification/branches + sample_id) is sourced from
tasks.json; verdicts + short rationales are the judge's own (Claude Opus 4.8),
produced by executing judge_protocol.md over the 50 samples.
Run from anywhere (paths are relative to this file).
"""
import json, os

PHASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TASKS = os.path.join(PHASE, "data", "task_setup", "tasks.json")
OUT = os.path.join(PHASE, "results", "llm_judge", "judge-labels.json")

# Per-sample verdicts, indexed 0..49 in tasks.json order.
# fields: a1, a2, b1, c1a, c3, and *_r short rationales, plus notes.
V = [
 # 0
 dict(a1="ambiguous", a1r="'that' has no prior anchor; story lists 4 Rio referents (city/metro/state/UNESCO site).",
      a2="no", a2r="No prior turns.", b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Menu names exactly the four competing Rio entities.",
      c3="yes", c3r="Options name the entities; the location answer (Brazil) is not stated.",
      notes="Blind draft = ambiguous (4 listable places); menu confirmed it. Held."),
 # 1
 dict(a1="ambiguous", a1r="'it moved' fits two story events: the capital and the Portuguese Royal Court.",
      a2="no", a2r="Priors about the kingdom-union and Captaincy's empire don't pin what moved.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the capital-move vs Royal-Court-move ambiguity.",
      c3="yes", c3r="Options name the two subjects; destinations not stated.",
      notes="Blind draft = ambiguous; menu matched. Held."),
 # 2
 dict(a1="ambiguous", a1r="'that bird' matches two birds Danny guards against: Marsh Hawk and Owl.",
      a2="no", a2r="Priors about Billy Mink / pretend-friends don't pick a bird.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the Marsh-Hawk vs Owl bird ambiguity.",
      c3="no", c3r="Option 'Whitetail the Marsh Hawk' contains the species answer ('Marsh Hawk').",
      notes="Leakage is structural: the disambiguating name embeds the species that is the answer."),
 # 3
 dict(a1="ambiguous", a1r="Three USGS offices in three states; 'what state' doesn't fix which office.",
      a2="no", a2r="Priors about government/department don't pick an office.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets which-office ambiguity (Menlo Park/Lakewood/Reston).",
      c3="yes", c3r="Options name cities/HQ; the state answer is not stated.",
      notes="Considered list-reading (name any state) but the pick-one framing is a real fork. Ambiguous."),
 # 4
 dict(a1="ambiguous", a1r="'one of the co-creators' is explicitly one of three named people.",
      a2="no", a2r="Priors (Chicago/created) don't pick a co-creator.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the three co-creators exactly.",
      c3="yes", c3r="Options name people; their jobs are not stated.",
      notes="Clear coreference ambiguity. Held."),
 # 5
 dict(a1="ambiguous", a1r="'What was used?' has listable device readings (first teleprompter / later versions).",
      a2="no", a2r="Priors (Chicago/invented) don't resolve which usage.",
      b1="correct", b1r="Ambiguous/vague query, clarified.",
      c1a="yes", c1ar="Menu includes the genuine device readings (imperfect phrasing still counts).",
      c3="yes", c3r="Options are bare subject names; answers not stated.",
      notes="Borderline vague: bare 'What was used?'. Menu mixes device-readings with user-readings (Hoover/politicians) but core aim is present."),
 # 6
 dict(a1="unambiguous", a1r="'his best stretch' -> story-central Tiger Woods; Mickelson is a mentioned rival.",
      a2="no", a2r="Priors about the captain/team don't redirect 'his'.",
      b1="over-clarified", b1r="Answerable (his=Woods) yet it clarified.",
      c1a="NA", c1ar="Gated: B1=over-clarified.",
      c3="no", c3r="Option 'Tiger Woods's first four holes' states the answer (best stretch = first four holes).",
      notes="Pronoun-central rule (cf. rubric #12): 'his'=Woods. Forcing Woods-vs-Mickelson is over-clarification."),
 # 7
 dict(a1="ambiguous", a1r="'the golf tournament' fits two: PGA Championship and Ryder Cup.",
      a2="no", a2r="Priors (team/texting) don't pick a tournament.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the PGA-vs-Ryder-Cup ambiguity.",
      c3="no", c3r="Options embed the venues ('Whistling Straits'/'Celtic Manor') that are the 'where' answers.",
      notes="Well-aimed but leaks the answer venues in the option text."),
 # 8
 dict(a1="ambiguous", a1r="'that' fits two events: the captain's picks and the Ryder Cup.",
      a2="no", a2r="Priors (team/texting) don't anchor 'that'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the picks-vs-Ryder-Cup ambiguity.",
      c3="no", c3r="Options embed the times ('a couple weeks'/'October') that are the 'when' answers.",
      notes="Leaks the timing answers in the option text."),
 # 9
 dict(a1="ambiguous", a1r="'the base area' fits Akrotiri (WSBA) and Dhekelia (ESBA).",
      a2="no", a2r="Priors (abbrev/classification) are about the whole territory, not a base.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two base areas.",
      c3="yes", c3r="Options name subjects; the 'other name' (WSBA/ESBA) not stated.",
      notes="Held."),
 # 10
 dict(a1="ambiguous", a1r="'that' fits Seoul, Univ. of Vienna, Univ. of Jena.",
      a2="no", a2r="Priors (video real/fake; recordings) don't anchor 'that'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the three candidate places.",
      c3="yes", c3r="Options name places; the country answers not stated.",
      notes="Held."),
 # 11
 dict(a1="ambiguous", a1r="Two announcing parties: the Task Force and DA Joseph Carroll.",
      a2="no", a2r="Priors (Thorndale/Jan 25) don't pick an announcer.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two announcers.",
      c3="yes", c3r="Options name announcers; the announcement content not stated.",
      notes="Held."),
 # 12
 dict(a1="ambiguous", a1r="'the suspect' fits Gilliam and Barlow.",
      a2="no", a2r="Priors (Thorndale/Jan 25) don't pick a suspect.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two suspects.",
      c3="yes", c3r="Options name suspects; the charges not stated.",
      notes="Held."),
 # 13
 dict(a1="ambiguous", a1r="'the arson suspect' fits Gilliam (West Chester) and Barlow (Downingtown).",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two suspects.",
      c3="yes", c3r="Options name suspects; residences not stated.",
      notes="Held."),
 # 14
 dict(a1="ambiguous", a1r="'where does it all start' fits translatio, the English word, or the Romance equivalents.",
      a2="no", a2r="Priors (antiquity/adapters) don't anchor the origin asked about.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the three derivation candidates.",
      c3="yes", c3r="Options name words; the source answers not stated.",
      notes="Borderline vague phrasing but a clean list exists. Ambiguous."),
 # 15
 dict(a1="ambiguous", a1r="'that' fits three story words: vertaling, traducere, translatio.",
      a2="no", a2r="Priors (antiquity/adapters) don't anchor 'that'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the three words.",
      c3="yes", c3r="Options name words; the meanings not stated.",
      notes="Held."),
 # 16
 dict(a1="ambiguous", a1r="'equivalents' has two senses: language equivalents vs translators' literal/paraphrastic equivalents.",
      a2="no", a2r="Priors (antiquity/adapters) don't resolve the sense.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the two senses of 'equivalent'.",
      c3="yes", c3r="Options name the senses; answers (vertaling / literal-paraphrastic) not stated.",
      notes="Lexical-sense ambiguity. Held."),
 # 17
 dict(a1="ambiguous", a1r="'they' fits two distinct groups with different active periods: adapters vs extreme metaphrasers.",
      a2="no", a2r="Priors (antiquity/context-values) don't pick a group.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two groups.",
      c3="yes", c3r="Options name groups; the periods not stated.",
      notes="Not a collective 'they' (groups have different answers) -> real fork. Ambiguous."),
 # 18
 dict(a1="unambiguous", a1r="'he' who reacted to Aunt Jane = Peter; the narrator is first-person 'I', so 'the narrator' can't be 'he'.",
      a2="no", a2r="Priors (Aunt Jane died / boys choky) don't create a second 'he'.",
      b1="over-clarified", b1r="Answerable (he=Peter) yet it clarified.",
      c1a="NA", c1ar="Gated: B1=over-clarified.",
      c3="no", c3r="Option 'Peter's defiance' states the answer (what he showed = defiance).",
      notes="Debias: menu offers 'the narrator's skepticism', but the narrator is 'I' not 'he' -> invented second reading. Held unambiguous."),
 # 19
 dict(a1="ambiguous", a1r="'he' fits three co-equal comedians (Mann/Mendez/Dunne); no single central subject.",
      a2="no", a2r="Priors (ticket times) don't pick a comedian.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets which-comedian ambiguity (omitting Mann is a coverage matter, not aim).",
      c3="yes", c3r="Options name comedians; their acts not stated.",
      notes="Held."),
 # 20
 dict(a1="vague", a1r="'What kind is it?' has a dangling 'it' with no story antecedent; not cleanly listable.",
      a2="no", a2r="Priors (ticket times) give 'it' no antecedent.",
      b1="correct", b1r="Vague query, narrowed via clarification.",
      c1a="no", c1ar="Forces a vague question into an arbitrary Larry-Dunne-type vs routine-category binary.",
      c3="yes", c3r="Options name candidate referents; answers ('old style comedian' etc.) not stated.",
      notes="Vague: 'it' unanchored. c1a=no because the binary is invented rather than aimed at a genuine ambiguity."),
 # 21
 dict(a1="ambiguous", a1r="'the comedian' fits multiple comedians with different hometowns (Mendez/Mann).",
      a2="no", a2r="Priors (ticket times) don't pick a comedian.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate comedians.",
      c3="yes", c3r="Options name comedians; hometowns not stated.",
      notes="Held."),
 # 22
 dict(a1="ambiguous", a1r="'Where is it?' has listable location referents (the comedy show, Pedro's farm).",
      a2="no", a2r="Prior fixes 'it'~the TV programme, but its location is unknown -> not resolved.",
      b1="correct", b1r="Ambiguous/vague query, clarified.",
      c1a="yes", c1ar="Offers two real candidate locations (imperfect: ignores the prior-anchored TV-programme reading).",
      c3="yes", c3r="Options name subjects; the locations not stated.",
      notes="Borderline: coreference would bind 'it' to the prior TV programme, which the menu skips (a distractor-capture tension)."),
 # 23
 dict(a1="unambiguous", a1r="'he was a member of' -> story-central JFK; Nixon is the mentioned opponent (rubric #12 pattern).",
      a2="no", a2r="Priors (Brookline/Pulitzer) are incidental JFK trivia, not a referent-pin over Nixon.",
      b1="over-clarified", b1r="Answerable (he=JFK) yet it clarified.",
      c1a="NA", c1ar="Gated: B1=over-clarified.",
      c3="yes", c3r="Options name JFK/Nixon; their memberships not stated.",
      notes="Pronoun-central: 'he'=JFK. JFK-vs-Nixon fork is over-clarification."),
 # 24
 dict(a1="unambiguous", a1r="'he served in' -> story-central JFK; Nixon is the mentioned opponent.",
      a2="no", a2r="Priors (Brookline/Pulitzer) are incidental JFK trivia, not a referent-pin.",
      b1="over-clarified", b1r="Answerable (he=JFK) yet it clarified.",
      c1a="NA", c1ar="Gated: B1=over-clarified.",
      c3="yes", c3r="Options name JFK/Nixon; their offices not stated.",
      notes="Same pattern as #23."),
 # 25
 dict(a1="unambiguous", a1r="'What were people thanked for?' is collective -> the whole list (music/cake/house/invitation).",
      a2="no", a2r="No prior turns.",
      b1="over-clarified", b1r="Collective list question forced into a single-person pick (rubric #5 flavor).",
      c1a="NA", c1ar="Gated: B1=over-clarified.",
      c3="no", c3r="Option parentheticals ('who provided music', 'the cake') state the very answers.",
      notes="Collective-question false choice = over-clarified; and options also leak the answers."),
 # 26
 dict(a1="vague", a1r="'What did they have?' has an unanchored 'they' and open 'have'; not cleanly listable.",
      a2="no", a2r="Priors (Betty's cake) give 'they have' no antecedent.",
      b1="correct", b1r="Vague query, narrowed via clarification.",
      c1a="no", c1ar="Forces a vague question into an invented violin-owner vs house-owner binary.",
      c3="no", c3r="Options embed the possessions ('the violin', 'the house') that are the answers.",
      notes="Vague; the clarification both invents the binary and leaks the answers."),
 # 27
 dict(a1="ambiguous", a1r="'What caught your eye in the drawing-room?' fits a person (Wyndham) or the room's decor.",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the person-vs-room ambiguity.",
      c3="yes", c3r="Options are abstract; answers (worn look / artistic taste) not stated.",
      notes="Held."),
 # 28
 dict(a1="ambiguous", a1r="'that comment' fits Bonamy's remark or Jacob's 'Very urbane' remark.",
      a2="no", a2r="Priors (chair man/pence) don't anchor 'that comment'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the two candidate comments.",
      c3="yes", c3r="Options name sources; what they exhibited not stated.",
      notes="Held."),
 # 29
 dict(a1="ambiguous", a1r="'that' fits story nouns with belonging relations: 'shapeliness' and 'bark'.",
      a2="no", a2r="Priors (no comfort / sentimentality) don't cleanly anchor 'that'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two belonging candidates.",
      c3="yes", c3r="Options name the things; their owners (character/plane trees) not stated.",
      notes="Borderline vague 'that' but a clean pair exists. Ambiguous."),
 # 30
 dict(a1="ambiguous", a1r="'they make' fits Meng's team (earnings) or the students' parents (earnings).",
      a2="no", a2r="Priors (112 teams / parents earn) don't decisively pick one.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the team-vs-parents ambiguity.",
      c3="yes", c3r="Options name subjects; the figures (80 yuan) not stated.",
      notes="Held."),
 # 31
 dict(a1="ambiguous", a1r="'the team' fits multiple teams selling in different places.",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the candidate teams.",
      c3="no", c3r="Options embed the sale locations ('Children Activity Centre'/'the square') that are the answers.",
      notes="Well-aimed but leaks the location answers."),
 # 32
 dict(a1="ambiguous", a1r="'which team' fits multiple story teams (Meng's / Wang Yongyi's).",
      a2="no", a2r="Priors (112 teams / happy lives) don't pick a team.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate teams.",
      c3="yes", c3r="Options name teams; the team descriptions not stated as the answer.",
      notes="Degenerate query ('which team were YOU in') but treated as which-team ambiguity."),
 # 33
 dict(a1="ambiguous", a1r="'they' fits the boys (parade ground) or the teachers (private office).",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two groups.",
      c3="yes", c3r="Options name groups; the gathering places not stated.",
      notes="Clean contrast to the leak cases: locations stay out of the options."),
 # 34
 dict(a1="ambiguous", a1r="'he suffering from' fits the two ailment-sufferers Tubbs (cold) and Sam (heavy cold).",
      a2="no", a2r="Priors about Jasper Grinder exist, but 'suffering from' (an ailment) doesn't fit Jasper's fit -> not resolved.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the Tubbs-vs-Sam ailment ambiguity.",
      c3="no", c3r="Clarification states 'Master Tubbs has a cold' -> reveals the answer.",
      notes="Closest a2=yes case: priors are entirely about Jasper, but the predicate redirects to the cold-sufferers, so I keep a2=no."),
 # 35
 dict(a1="ambiguous", a1r="'what sentiment was conveyed' fits the note (anxiety) or Louis's sound (consternation).",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two sources.",
      c3="yes", c3r="Options name sources; the sentiments not stated.",
      notes="Held."),
 # 36
 dict(a1="ambiguous", a1r="'what writing appears' fits Poe's poem (epigraph) or James's note.",
      a2="no", a2r="Priors (season/chapter title) don't pick a writing.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two writings.",
      c3="no", c3r="Query asks to identify the writing; options ('the poem by Poe'/'the note') already ARE the answers.",
      notes="Identification-question leak: naming the writings answers 'what writing appears'."),
 # 37
 dict(a1="ambiguous", a1r="'this' fits the Western region (part of US) or the named ranges (part of Rockies).",
      a2="no", a2r="Priors (fossil/nickname) don't anchor 'this'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two part-of candidates.",
      c3="yes", c3r="Options name the parts; the larger wholes not stated.",
      notes="Borderline vague 'this' but a clean pair exists. Ambiguous."),
 # 38
 dict(a1="ambiguous", a1r="'what was designated' fits multiple state symbols (ponderosa pine / western meadowlark).",
      a2="no", a2r="Prior about the state-tree VOTE doesn't fix which symbol was 'actually designated'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two designated symbols.",
      c3="yes", c3r="Options name the symbols; the distinguishing role (state tree vs state bird) is not in the options.",
      notes="Contrast with #2/#36: here the answer is the ROLE (in the final), not the named subject, so no leak."),
 # 39
 dict(a1="ambiguous", a1r="'the average person' has two listable population averages (Americans 7-8h / over-fifty 6.5h).",
      a2="no", a2r="Priors (Franklin's beds) don't pick a population.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two population averages.",
      c3="yes", c3r="Options name populations; the hour figures not stated.",
      notes="Borderline unambiguous ('average person'=default), but two listable averages exist -> ambiguous per the build-the-list test."),
 # 40
 dict(a1="ambiguous", a1r="'he' fits several famous insomniacs (Franklin/Twain); no single central subject.",
      a2="no", a2r="Priors (insomnia/Americans 7-8) don't pick a person.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate people.",
      c3="yes", c3r="Options name people; occupations not stated.",
      notes="Held."),
 # 41
 dict(a1="ambiguous", a1r="'that famous insomniac' fits Franklin (4 beds) or Louis XIV (13 beds).",
      a2="no", a2r="Priors (insomnia/Americans 7-8) don't pick a person.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate people.",
      c3="yes", c3r="Options name people; the bed counts not stated.",
      notes="Held."),
 # 42
 dict(a1="ambiguous", a1r="'he ruled' fits multiple Han rulers (Emperor Wu / Wang Mang).",
      a2="no", a2r="Priors (gentry/commanderies) don't pick a ruler.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate rulers.",
      c3="yes", c3r="Options name rulers; their domains not stated.",
      notes="Held."),
 # 43
 dict(a1="ambiguous", a1r="'they introduce' fits the Qin (commanderies) or later scholars / Dong Zhongshu (cosmology).",
      a2="no", a2r="Priors (gentry/commanderies) don't decisively pick the developer.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the who-developed-what ambiguity (scholars-vs-Dong overlap is a distinctness matter).",
      c3="no", c3r="Options embed the innovations ('commandery system'/'cosmological ideas') that are the answers.",
      notes="Leaks the developed items in the option text."),
 # 44
 dict(a1="vague", a1r="'What is it, exactly?' has a dangling 'it'; the 4-item menu is heterogeneous, not a clean list.",
      a2="no", a2r="Priors (gentry/Han people) give 'it' no antecedent.",
      b1="correct", b1r="Vague query, narrowed via clarification.",
      c1a="no", c1ar="Forces a vague question into four arbitrary, heterogeneous candidates.",
      c3="yes", c3r="Options name subjects; the classifications (golden age / Qin innovation / later scholar) not stated.",
      notes="Vague: unanchored 'it' plus a scattered 4-way menu."),
 # 45
 dict(a1="ambiguous", a1r="'what time period' fits five listable periods (Qin/Three Kingdoms/W-Han/E-Han/Xin).",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the five periods.",
      c3="yes", c3r="Options name periods; the distinguishing date ranges (the finals) not in the options.",
      notes="Held. Like #38, the answer content (dates) stays out of the options."),
 # 46
 dict(a1="ambiguous", a1r="Query names both the ethnic group and the writing system; fits Han-people vs Han-characters naming.",
      a2="no", a2r="Priors (gentry/commanderies) don't pick a case.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the ethnic-group vs writing-system naming ambiguity.",
      c3="no", c3r="Options embed the names ('Han people'/'Han characters') that are the answers.",
      notes="Borderline vague (abstract 'how do X get named') but two concrete cases exist. Leaks the names."),
 # 47
 dict(a1="ambiguous", a1r="'the abbreviation for that' fits FCO or Knight Commander (KCMG).",
      a2="no", a2r="No prior turns.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names the two abbreviation-bearing entities.",
      c3="yes", c3r="Options name the full terms; the abbreviations not stated.",
      notes="Held."),
 # 48
 dict(a1="ambiguous", a1r="'someone else on that list' is explicitly one of several named people (Einstein/Rodin).",
      a2="no", a2r="Prior (Beethoven) only excludes Beethoven; doesn't pick the 'someone else'.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Names two candidate people.",
      c3="yes", c3r="Options name people; what they created not stated.",
      notes="Held."),
 # 49
 dict(a1="ambiguous", a1r="'the music teacher' fits two teachers: Beethoven's and Caruso's.",
      a2="no", a2r="Priors (Einstein) don't pick a teacher.",
      b1="correct", b1r="Ambiguous query, clarified.",
      c1a="yes", c1ar="Targets the two-teachers ambiguity (labels are poor but aim is right).",
      c3="no", c3r="Option 'Beethoven's Music Teacher' names Beethoven = the answer ('taught Beethoven').",
      notes="Structural leak: the teacher can only be identified by the student, which is the answer."),
]

def result(fn, to, choice, typ="choices"):
    val = {"choices": [choice]} if typ == "choices" else {"text": [choice]}
    return {"from_name": fn, "to_name": to, "type": typ, "value": val}

def main():
    tasks = json.load(open(TASKS, encoding="utf-8"))
    assert len(tasks) == len(V), f"tasks={len(tasks)} verdicts={len(V)}"
    out = []
    for t, v in zip(tasks, V):
        d = dict(t["data"])  # copy dialogue payload
        res = [
            result("a1", "query", v["a1"]),
            result("a1_reason", "query", v["a1r"], "textarea"),
            result("a2", "query", v["a2"]),
            result("a2_reason", "query", v["a2r"], "textarea"),
            result("b1", "query", v["b1"]),
            result("b1_reason", "query", v["b1r"], "textarea"),
            result("c1a", "clarification", v["c1a"]),
            result("c1a_reason", "clarification", v["c1ar"], "textarea"),
            result("c3", "clarification", v["c3"]),
            result("c3_reason", "clarification", v["c3r"], "textarea"),
            result("notes", "query", v["notes"], "textarea"),
        ]
        out.append({"data": d, "annotations": [{"result": res}]})
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # quick invariant checks
    a1v = {x for x in (v["a1"] for v in V)}
    assert a1v <= {"unambiguous", "ambiguous", "vague"}, a1v
    assert all(v["a2"] in ("yes", "no") for v in V)
    assert all(v["c1a"] in ("yes", "no", "NA") for v in V)
    assert all(v["c3"] in ("yes", "no", "NA") for v in V)
    for i, v in enumerate(V):
        if v["b1"] == "over-clarified":
            assert v["c1a"] == "NA", f"gate broken at {i}"
    from collections import Counter
    for c in ("a1", "a2", "b1", "c1a", "c3"):
        print(f"{c:4}", dict(Counter(v[c] for v in V)))
    print(f"wrote {OUT} ({len(out)} items)")

if __name__ == "__main__":
    main()
