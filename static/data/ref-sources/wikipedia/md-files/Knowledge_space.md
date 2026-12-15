---
title: "Knowledge space"
source: https://en.wikipedia.org/wiki/Knowledge_space
revision: 1296952787
permalink: https://en.wikipedia.org/w/index.php?oldid=1296952787
last_modified: 2025-06-23T09:14:00Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [mathematical psychology](https://en.wikipedia.org/wiki/Mathematical_psychology) and [education theory](https://en.wikipedia.org/wiki/Education_theory), a **knowledge space** is a [combinatorial](https://en.wikipedia.org/wiki/Combinatorics) [structure](https://en.wikipedia.org/wiki/Data_structure) used to formulate [mathematical models](https://en.wikipedia.org/wiki/Mathematical_model) describing the progression of a human [learner](https://en.wikipedia.org/wiki/Learning).[\[1\]](#cite_note-1) Knowledge spaces were introduced in 1985 by [Jean-Paul Doignon](https://en.wikipedia.org/wiki/Jean-Paul_Doignon?action=edit&redlink=1) and [Jean-Claude Falmagne](https://en.wikipedia.org/wiki/Jean-Claude_Falmagne),[\[2\]](#cite_note-2) and remain in extensive use in the education theory.[\[3\]](#cite_note-3)[\[4\]](#cite_note-4) Modern applications include two [computerized tutoring](https://en.wikipedia.org/wiki/Automated_tutoring) systems, [ALEKS](https://en.wikipedia.org/wiki/ALEKS)[\[5\]](#cite_note-5) and the defunct [RATH](https://en.wikipedia.org/wiki/RATH?action=edit&redlink=1).[\[6\]](#cite_note-6)

Formally, a knowledge space assumes that a domain of knowledge is a [collection](https://en.wikipedia.org/wiki/Set_(mathematics)) of concepts or skills, each of which must be eventually [mastered](https://en.wikipedia.org/wiki/Mastery). Not all concepts are interchangeable; some require other concepts as prerequisites. Conversely, [competency](https://en.wikipedia.org/wiki/Competence_(human_resources)) at one skill may ease the acquisition of another through similarity. A knowledge space marks out which collections of skills are *feasible*: they can be learned without mastering any other skills. Under reasonable assumptions, the collection of feasible competencies forms the mathematical structure known as an [antimatroid](https://en.wikipedia.org/wiki/Antimatroid).

Researchers and educators usually explore the structure of a discipline's knowledge space as a [latent class model](https://en.wikipedia.org/wiki/Latent_class_model).[\[7\]](#cite_note-7)

## Motivation

Knowledge Space Theory attempts to address shortcomings of [standardized testing](https://en.wikipedia.org/wiki/Standardized_test) when used in educational [psychometry](https://en.wikipedia.org/wiki/Psychometrics). Common tests, such as the [SAT](https://en.wikipedia.org/wiki/SAT) and [ACT](https://en.wikipedia.org/wiki/ACT_(test)), compress a student's knowledge into a very small range of [ordinal](https://en.wikipedia.org/wiki/Ordinal_data) [ranks](https://en.wikipedia.org/wiki/Ranking), in the process effacing the conceptual dependencies between questions. Consequently, the tests cannot distinguish between true understanding and [guesses](https://en.wikipedia.org/wiki/Guessing), nor can they identify a student's particular weaknesses, only the general proportion of skills mastered. The goal of knowledge space theory is to provide a language by which [exams](https://en.wikipedia.org/wiki/Exam) can communicate[\[8\]](#cite_note-8)

- *What the student can do* and
- *What the student is ready to learn*.

## Model structure

Knowledge Space Theory-based models presume that an [educational subject](https://en.wikipedia.org/wiki/Subject_(documents)) S can be modeled as a [finite set](https://en.wikipedia.org/wiki/Finite_set) Q of [concepts](https://en.wikipedia.org/wiki/Concept), skills, or topics. Each *feasible state of knowledge* about S is then a [subset](https://en.wikipedia.org/wiki/Subset) of Q; the set of all such feasible states is K. The precise term for the information (*Q*, *K*) depends on the extent to which K satisfies certain [axioms](https://en.wikipedia.org/wiki/Axiom):

- A **knowledge structure** assumes that K contains the [empty set](https://en.wikipedia.org/wiki/Empty_set) (a student may know nothing about S) and Q itself (a student may have fully mastered S).

- A **knowledge space** is a knowledge structure that is closed under [set union](https://en.wikipedia.org/wiki/Union_(set_theory)): if, for each topic, there is an expert in a [class](https://en.wikipedia.org/wiki/Form_(education)) on that topic, then it is possible, with enough time and effort, for each student in the class to become an expert on all those topics simultaneously.

- A **quasi-ordinal knowledge space** is a knowledge space that is also closed under [set intersection](https://en.wikipedia.org/wiki/Intersection_(set_theory)): if student a knows topics A and B; and student c knows topics B and C; then it is possible for another student b to know only topic B.

- A **well-graded knowledge space** or **learning space** is a knowledge space satisfying the following axiom:

  > If *S*∈*K*, then there exists *x*∈*S* such that *S*\\*x*}∈*K*

  In educational terms, any feasible body of knowledge can be learned one concept at a time.

### Prerequisite partial order

The more contentful axioms associated with quasi-ordinal and well-graded knowledge spaces each imply that the knowledge space forms a well-understood (and heavily studied) mathematical structure:

- A quasi-ordinal knowledge space can be associated with a [distributive lattice](https://en.wikipedia.org/wiki/Distributive_lattice) under set union and set intersection. The name "quasi-ordinal" arises from [Birkhoff's representation theorem](https://en.wikipedia.org/wiki/Birkhoff's_representation_theorem), which explains that distributive lattices [uniquely correspond](https://en.wikipedia.org/wiki/Bijection) to [partial orders](https://en.wikipedia.org/wiki/Partial_order).
- A well-graded knowledge space is an [antimatroid](https://en.wikipedia.org/wiki/Antimatroid), a type of mathematical structure that describes certain problems solvable with a [greedy algorithm](https://en.wikipedia.org/wiki/Greedy_algorithm).

In either case, the mathematical structure implies that [set inclusion](https://en.wikipedia.org/wiki/Set_inclusion) defines [partial order](https://en.wikipedia.org/wiki/Partial_Order) on K, interpretable as an [educational prerequirement](https://en.wikipedia.org/wiki/Curriculum#Higher_education): if *a*(⪯)*b* in this partial order, then a must be learned before b.

### Inner and outer fringe

The prerequisite partial order does not uniquely identify a [curriculum](https://en.wikipedia.org/wiki/Curriculum); some concepts may lead to a variety of other possible topics. But the [covering relation](https://en.wikipedia.org/wiki/Covering_relation) associated with the prerequisite partial does control curricular structure: if students know a before a lesson and b immediately after, then b must cover a in the partial order. In such a circumstance, the new topics covered between a and b constitute the **outer fringe** of a ("what the student was ready to learn") and the **inner fringe** of b ("what the student just learned").

## Construction of knowledge spaces

In practice, there exist several methods to construct knowledge spaces. The most frequently used method is querying experts. There exist several querying algorithms that allow one or several experts to construct a knowledge space by answering a sequence of simple questions.[\[9\]](#cite_note-9)[\[10\]](#cite_note-10)[\[11\]](#cite_note-11)

Another method is to construct the knowledge space by explorative data analysis (for example by [item tree analysis](https://en.wikipedia.org/wiki/Item_tree_analysis)) from data.[\[12\]](#cite_note-12)[\[13\]](#cite_note-13) A third method is to derive the knowledge space from an analysis of the problem solving processes in the corresponding domain.[\[14\]](#cite_note-14)

## References

1.  <span id="cite_note-1">[↑](#cite_ref-1) Doignon, J.-P.; [Falmagne, J.-Cl.](https://en.wikipedia.org/wiki/Jean-Claude_Falmagne) (1999), *Knowledge Spaces*, Springer-Verlag, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3-540-64501-6](https://en.wikipedia.org/wiki/Special:BookSources/978-3-540-64501-6).</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) Doignon, J.-P.; [Falmagne, J.-Cl.](https://en.wikipedia.org/wiki/Jean-Claude_Falmagne) (1985), "Spaces for the assessment of knowledge", *International Journal of Man-Machine Studies*, **23** (2): 175–196, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/S0020-7373(85)80031-6](https://doi.org/10.1016%2FS0020-7373%2885%2980031-6).</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Falmagne, J.-Cl.](https://en.wikipedia.org/wiki/Jean-Claude_Falmagne); Albert, D.; Doble, C.; [Eppstein, D.](https://en.wikipedia.org/wiki/David_Eppstein); Hu, X. (2013), *Knowledge Spaces. Applications in Education*, Springer.</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) A [bibliography on knowledge spaces](http://kst.hockemeyer.at/kst-bib.html) [Archived](https://web.archive.org/web/20161220143409/http://kst.hockemeyer.at/kst-bib.html) 2016-12-20 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine) maintained by Cord Hockemeyer contains over 400 publications on the subject.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) [Introduction to Knowledge Spaces: Theory and Applications](http://wundt.uni-graz.at/MathPsych/cda/overview_sokrates.htm) [Archived](https://web.archive.org/web/20120208043055/http://wundt.uni-graz.at/MathPsych/cda/overview_sokrates.htm) 2012-02-08 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine), Christof Körner, Gudrun Wesiak, and Cord Hockemeyer, 1999 and 2001.</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) ["Homepage of RATH"](https://web.archive.org/web/20070630200637/http://wundt.kfunigraz.ac.at/rath/). Archived from [the original](http://wundt.kfunigraz.ac.at/rath/) on 2007-06-30.</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) Schrepp, M. (2005), "About the connection between knowledge structures and latent class models", *Methodology*, **1** (3): 93–103, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1027/1614-2241.1.3.93](https://doi.org/10.1027%2F1614-2241.1.3.93).</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) Jean-Paul Doignon, Jean-Claude Falmagne (2015). "Knowledge Spaces and Learning Spaces". [arXiv](https://en.wikipedia.org/wiki/ArXiv_(identifier)):[1511.06757](https://arxiv.org/abs/1511.06757) \[[math.CO](https://arxiv.org/archive/math.CO)\].</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) Koppen, M. (1993), "Extracting human expertise for constructing knowledge spaces: An algorithm", *Journal of Mathematical Psychology*, **37**: 1–20, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1006/jmps.1993.1001](https://doi.org/10.1006%2Fjmps.1993.1001).</span>
10. <span id="cite_note-10">[↑](#cite_ref-10) Koppen, M.; Doignon, J.-P. (1990), "How to build a knowledge space by querying an expert", *Journal of Mathematical Psychology*, **34** (3): 311–331, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0022-2496(90)90035-8](https://doi.org/10.1016%2F0022-2496%2890%2990035-8), [hdl](https://en.wikipedia.org/wiki/Hdl_(identifier)):[2013/ULB-DIPOT:oai:dipot.ulb.ac.be:2013/166478](https://hdl.handle.net/2013%2FULB-DIPOT%3Aoai%3Adipot.ulb.ac.be%3A2013%2F166478).</span>
11. <span id="cite_note-11">[↑](#cite_ref-11) Schrepp, M.; Held, T. (1995), "A simulation study concerning the effect of errors on the establishment of knowledge spaces by querying experts", *Journal of Mathematical Psychology*, **39** (4): 376–382, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1006/jmps.1995.1035](https://doi.org/10.1006%2Fjmps.1995.1035)</span>
12. <span id="cite_note-12">[↑](#cite_ref-12) Schrepp, M. (1999), "Extracting knowledge structures from observed data", *[British Journal of Mathematical and Statistical Psychology](https://en.wikipedia.org/wiki/British_Journal_of_Mathematical_and_Statistical_Psychology)*, **52** (2): 213–224, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1348/000711099159071](https://doi.org/10.1348%2F000711099159071)</span>
13. <span id="cite_note-13">[↑](#cite_ref-13) Schrepp, M. (2003), ["A method for the analysis of hierarchical dependencies between items of a questionnaire"](https://web.archive.org/web/20160303173146/http://www.dgps.de/fachgruppen/methoden/mpr-online/issue19/art3/mpr106_04.pdf) (PDF), *Methods of Psychological Research Online*, **19**: 43–79, archived from [the original](http://www.dgps.de/fachgruppen/methoden/mpr-online/issue19/art3/mpr106_04.pdf) (PDF) on 2016-03-03, retrieved 2009-07-16</span>
14. <span id="cite_note-14">[↑](#cite_ref-14) Albert, D.; Lukas, J. (1999), *Knowledge Spaces: Theories, Empirical Research, Applications*, Lawrence Erlbaum Associates, Mahwah, NJ</span>
