---
title: "Self-similarity"
source: https://en.wikipedia.org/wiki/Self-similarity
revision: 1376888850
permalink: https://en.wikipedia.org/w/index.php?oldid=1376888850
last_modified: 2026-09-26T20:16:43Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![A Koch snowflake has an infinitely repeating self-similarity when it is magnified.](https://thumb.wikimedia.org/wikipedia/commons/thumb/2/20/KochSnowGif16_800x500_2.gif/250px-KochSnowGif16_800x500_2.gif)

![Standard (trivial) self-similarity \[ 1 \]](https://thumb.wikimedia.org/wikipedia/commons/thumb/7/7c/Standard_self-similarity.png/330px-Standard_self-similarity.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), a **self-similar** object is exactly or approximately [similar](https://en.wikipedia.org/wiki/Similarity_(geometry)) to a part of itself (i.e., the whole has the same shape as one or more of the parts). Many objects in the real world, such as [coastlines](https://en.wikipedia.org/wiki/Coastline), are statistically self-similar: parts of them show the same statistical properties at many scales.[\[2\]](#cite_note-Mandelbrot_Science_1967-2) Self-similarity is a typical property of [fractals](https://en.wikipedia.org/wiki/Fractal). [Scale invariance](https://en.wikipedia.org/wiki/Scale_invariance) is an exact form of self-similarity where at any magnification there is a smaller piece of the object that is [similar](https://en.wikipedia.org/wiki/Similarity_(geometry)) to the whole. For instance, a side of the [Koch snowflake](https://en.wikipedia.org/wiki/Koch_snowflake) is both [symmetrical](https://en.wikipedia.org/wiki/Symmetrical) and scale-invariant; it can be continually magnified 3x without changing shape.

[Peitgen](https://en.wikipedia.org/wiki/Heinz-Otto_Peitgen) *et al.* explain the concept as such:

> If parts of a figure are small replicas of the whole, then the figure is called *self-similar*....A figure is *strictly self-similar* if the figure can be decomposed into parts which are exact replicas of the whole. Any arbitrary part contains an exact replica of the whole figure.[\[3\]](#cite_note-3)

Since mathematically, a fractal may show self-similarity under arbitrary magnification, it is impossible to recreate this physically. Peitgen *et al.* suggest studying self-similarity using approximations:

> In order to give an operational meaning to the property of self-similarity, we are necessarily restricted to dealing with finite approximations of the limit figure. This is done using the method which we will call box self-similarity where measurements are made on finite stages of the figure using grids of various sizes.[\[4\]](#cite_note-Classroom-4)

This vocabulary was introduced by [Benoit Mandelbrot](https://en.wikipedia.org/wiki/Benoit_Mandelbrot) in 1964.[\[5\]](#cite_note-5)

## Self-affinity

![A self-affine fractal with Hausdorff dimension = 1.8272](https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0d/Self-affine_set.png/250px-Self-affine_set.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), **self-affinity** is a feature of a [fractal](https://en.wikipedia.org/wiki/Fractal) whose pieces are [scaled](https://en.wikipedia.org/wiki/Scaling_(geometry)) by different amounts in the *x* and *y* directions. This means that to appreciate the self-similarity of these fractal objects, they have to be rescaled using an [anisotropic](https://en.wikipedia.org/wiki/Anisotropic) [affine transformation](https://en.wikipedia.org/wiki/Affine_transformation).[\[6\]](#cite_note-6)

## Definition

A [compact](https://en.wikipedia.org/wiki/Compact_space) [topological space](https://en.wikipedia.org/wiki/Topological_space) *X* is self-similar if there exists a [finite set](https://en.wikipedia.org/wiki/Finite_set) *S* indexing a set of non-[surjective](https://en.wikipedia.org/wiki/Surjective) [homeomorphisms](https://en.wikipedia.org/wiki/Homeomorphism) $\{ f_s : s\in S \}$ for which[\[7\]](#cite_note-7)

$X=\bigcup_{s\in S} f_s(X)$

If $X\subset Y$, we call *X* self-similar if it is the only [non-empty](https://en.wikipedia.org/wiki/Non-empty_set) [subset](https://en.wikipedia.org/wiki/Subset) of *Y* such that the equation above holds for $\{ f_s : s\in S \}$. We call.[\[8\]](#cite_note-8)

$\mathfrak{L}=(X,S,\{ f_s : s\in S \} )$

a *self-similar structure*. The homeomorphisms may be [iterated](https://en.wikipedia.org/wiki/Iterated_function), resulting in an [iterated function system](https://en.wikipedia.org/wiki/Iterated_function_system). The composition of functions creates the algebraic structure of a [monoid](https://en.wikipedia.org/wiki/Monoid). When the set *S* has only two elements, the monoid is known as the [dyadic monoid](https://en.wikipedia.org/wiki/Dyadic_monoid). The dyadic monoid can be visualized as an infinite [binary tree](https://en.wikipedia.org/wiki/Binary_tree); more generally, if the set *S* has *p* elements, then the monoid may be represented as a [p-adic](https://en.wikipedia.org/wiki/P-adic_number) tree.

The group of [automorphisms](https://en.wikipedia.org/wiki/Automorphism) of the dyadic monoid is the [modular group](https://en.wikipedia.org/wiki/Modular_group); the automorphisms can be pictured as [hyperbolic rotations](https://en.wikipedia.org/wiki/Hyperbolic_coordinates) of the binary tree.

A more general notion than self-similarity is [self-affinity](https://en.wikipedia.org/wiki/Self-affinity).

## Examples

![Self-similarity in the Mandelbrot set shown by zooming in on the Feigenbaum point at (−1.401155189..., 0)](https://upload.wikimedia.org/wikipedia/commons/7/76/Feigenbaumzoom.gif)

![An image of the Barnsley fern which exhibits affine self-similarity](https://thumb.wikimedia.org/wikipedia/commons/thumb/4/4b/Fractal_fern_explained.png/330px-Fractal_fern_explained.png)

The [Cantor discontinuum](https://en.wikipedia.org/wiki/Cantor_discontinuum) is self-similar since any of its closed subsets is a continuous image of the discontinuum.[\[9\]](#cite_note-9)

The [Mandelbrot set](https://en.wikipedia.org/wiki/Mandelbrot_set) is also self-similar around [Misiurewicz points](https://en.wikipedia.org/wiki/Misiurewicz_point).

Self-similarity has important consequences for the design of computer networks, as typical network traffic has self-similar properties. For example, in [teletraffic engineering](https://en.wikipedia.org/wiki/Teletraffic_engineering), [packet switched](https://en.wikipedia.org/wiki/Packet_switched) data traffic patterns seem to be statistically self-similar.[\[10\]](#cite_note-:0-10) This property means that simple models using a [Poisson distribution](https://en.wikipedia.org/wiki/Poisson_distribution) are inaccurate, and networks designed without taking self-similarity into account are likely to function in unexpected ways.[\[10\]](#cite_note-:0-10)

Similarly, [stock market](https://en.wikipedia.org/wiki/Stock_market) movements are described as displaying [self-affinity](https://en.wikipedia.org/wiki/Self-affinity), i.e. they appear self-similar when transformed via an appropriate [affine transformation](https://en.wikipedia.org/wiki/Affine_transformation) for the level of detail being shown.[\[11\]](#cite_note-11) [Andrew Lo](https://en.wikipedia.org/wiki/Andrew_Lo) describes stock market log return self-similarity in [econometrics](https://en.wikipedia.org/wiki/Econometrics).[\[12\]](#cite_note-12)

[Finite subdivision rules](https://en.wikipedia.org/wiki/Finite_subdivision_rules) are a powerful technique for building self-similar sets, including the [Cantor set](https://en.wikipedia.org/wiki/Cantor_set) and the [Sierpinski triangle](https://en.wikipedia.org/wiki/Sierpinski_triangle).[\[13\]](#cite_note-13)

Some [space filling curves](https://en.wikipedia.org/wiki/Space_filling_curves), such as the [Peano curve](https://en.wikipedia.org/wiki/Peano_curve) and [Moore curve](https://en.wikipedia.org/wiki/Moore_curve), also feature properties of self-similarity.[\[14\]](#cite_note-14)

![A triangle subdivided repeatedly using barycentric subdivision . The complement of the large circles becomes a Sierpinski carpet .](https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0e/RepeatedBarycentricSubdivision.png/250px-RepeatedBarycentricSubdivision.png)

### In cybernetics

The [viable system model](https://en.wikipedia.org/wiki/Viable_system_model) of [Stafford Beer](https://en.wikipedia.org/wiki/Stafford_Beer) is an organizational model with an affine self-similar hierarchy, where a given viable system is one element of the System One of a viable system one recursive level higher up, and for whom the elements of its System One are viable systems one recursive level lower down.

### In nature

![Close-up of a Romanesco broccoli](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/91/Flickr_-_cyclonebill_-_Romanesco.jpg/250px-Flickr_-_cyclonebill_-_Romanesco.jpg)

Self-similarity can be found in nature, as well. Plants, such as [Romanesco broccoli](https://en.wikipedia.org/wiki/Romanesco_broccoli), exhibit strong self-similarity.

### In music

- Strict [canons](https://en.wikipedia.org/wiki/Canon_(music)) display various types and amounts of self-similarity, as do sections of [fugues](https://en.wikipedia.org/wiki/Fugue_(music)).
- A [Shepard tone](https://en.wikipedia.org/wiki/Shepard_tone) is self-similar in the frequency or wavelength domains.
- The Danish composer [Per Nørgård](https://en.wikipedia.org/wiki/Per_Nørgård) made use of a self-similar [integer sequence](https://en.wikipedia.org/wiki/Integer_sequence) named the [infinity series](https://en.wikipedia.org/wiki/Infinity_series) in much of his music.
- In the research field of [music information retrieval](https://en.wikipedia.org/wiki/Music_information_retrieval), self-similarity commonly refers to the fact that music often consists of parts that are repeated in time.[\[15\]](#cite_note-15) In other words, music is self-similar under temporal translation, rather than (or in addition to) under scaling.[\[16\]](#cite_note-16)

## See also

- [Droste effect](https://en.wikipedia.org/wiki/Droste_effect)
- [Golden ratio](https://en.wikipedia.org/wiki/Golden_ratio)
- [Logarithmic spiral](https://en.wikipedia.org/wiki/Logarithmic_spiral)
- [Long-range dependency](https://en.wikipedia.org/wiki/Long-range_dependency)
- [Non-well-founded set theory](https://en.wikipedia.org/wiki/Non-well-founded_set_theory)
- [Recursion](https://en.wikipedia.org/wiki/Recursion)
- [Self-dissimilarity](https://en.wikipedia.org/wiki/Self-dissimilarity)
- [Self-reference](https://en.wikipedia.org/wiki/Self-reference)
- [Self-replication](https://en.wikipedia.org/wiki/Self-replication)
- [Self-similarity of network data analysis](https://en.wikipedia.org/wiki/Self-similarity_of_network_data_analysis)
- [Self-similar process](https://en.wikipedia.org/wiki/Self-similar_process)
- [Teragon](https://en.wikipedia.org/wiki/Teragon)
- [Tessellation](https://en.wikipedia.org/wiki/Tessellation)
- [Tweedie distributions](https://en.wikipedia.org/wiki/Tweedie_distributions)
- [Zipf's law](https://en.wikipedia.org/wiki/Zipf's_law)
- [Fractal](https://en.wikipedia.org/wiki/Fractal)

## References

1.  <span id="cite_note-1">[↑](#cite_ref-1) Mandelbrot, Benoit B. (1982). *The Fractal Geometry of Nature*, p. 44. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0716711865](https://en.wikipedia.org/wiki/Special:BookSources/978-0716711865).</span>
2.  <span id="cite_note-Mandelbrot_Science_1967-2">[↑](#cite_ref-Mandelbrot_Science_1967_2-0) Mandelbrot, Benoit B. (5 May 1967). ["How long is the coast of Britain? Statistical self-similarity and fractional dimension"](https://web.archive.org/web/20211019193011/http://ena.lp.edu.ua:8080/handle/ntb/52473). *[Science](https://en.wikipedia.org/wiki/Science_(journal))*. New Series. **156** (3775): 636–638. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1967Sci...156..636M](https://scixplorer.org/abs/1967Sci...156..636M). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1126/science.156.3775.636](https://doi.org/10.1126%2Fscience.156.3775.636). [PMID](https://en.wikipedia.org/wiki/PMID_(identifier)) [17837158](https://pubmed.ncbi.nlm.nih.gov/17837158). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [15662830](https://api.semanticscholar.org/CorpusID:15662830). Archived from [the original](http://ena.lp.edu.ua:8080/handle/ntb/52473) on 19 October 2021. Retrieved 12 November 2020. [PDF](http://users.math.yale.edu/~bbm3/web_pdfs/howLongIsTheCoastOfBritain.pdf)</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) Peitgen, Heinz-Otto; Jürgens, Hartmut; Saupe, Dietmar; Maletsky, Evan; Perciante, Terry; and Yunker, Lee (1991). *Fractals for the Classroom: Strategic Activities Volume One*, p. 21. Springer-Verlag, New York. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-97346-X](https://en.wikipedia.org/wiki/Special:BookSources/0-387-97346-X) and [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-97346-X](https://en.wikipedia.org/wiki/Special:BookSources/3-540-97346-X).</span>
4.  <span id="cite_note-Classroom-4">[↑](#cite_ref-Classroom_4-0) Peitgen, et al (1991), pp. 2–3.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) Comment j'ai découvert les fractales, Interview de [Benoit Mandelbrot](https://en.wikipedia.org/wiki/Benoit_Mandelbrot), La Recherche <https://www.larecherche.fr/math%C3%A9matiques-histoire-des-sciences/%C2%AB-comment-jai-d%C3%A9couvert-les-fractales-%C2%BB></span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Arneodo, A.; Decoster, N.; Roux, S. G. (2000). ["A wavelet-based method for multifractal image analysis. I. Methodology and test applications on isotropic and anisotropic random rough surfaces"](https://perso.ens-lyon.fr/stephane.roux/data/EPJBv15n3part1.pdf) (PDF). *The European Physical Journal B*. **15** (3): 567. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[2000EPJB...15..567A](https://scixplorer.org/abs/2000EPJB...15..567A). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/s100510051161](https://doi.org/10.1007%2Fs100510051161).</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) ["Self-similar carpets over finite fields"](https://home.mathematik.uni-freiburg.de/prunescu/SelfSim.pdf) (PDF). *Mathematical Institute Albert Ludwigs University of Freiburg*. Retrieved 19 November 2025.</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) ["Self-similar carpets over finite fields"](https://home.mathematik.uni-freiburg.de/prunescu/SelfSim.pdf) (PDF). *Mathematical Institute Albert Ludwigs University of Freiburg*. Retrieved 19 November 2025.</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) [Kazimierz Kuratowski](https://en.wikipedia.org/wiki/Kazimierz_Kuratowski) (1972) Leo F. Boron, translator, *Introduction to Set Theory and Topology*, second edition, ch XVI, § 8 The Cantor Discontinuum, page 210 to 15, [Pergamon Press](https://en.wikipedia.org/wiki/Pergamon_Press)</span>
10. <span id="cite_note-:0-10">[1](#cite_ref-:0_10-0) [2](#cite_ref-:0_10-1) Leland, W.E.; Taqqu, M.S.; et al. (January 1995). ["On the self-similar nature of Ethernet traffic (extended version)"](http://ccr.sigcomm.org/archive/1995/jan95/ccr-9501-leland.pdf) (PDF). *IEEE/ACM Transactions on Networking*. **2** (1): 1–15. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1109/90.282603](https://doi.org/10.1109%2F90.282603). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [6011907](https://api.semanticscholar.org/CorpusID:6011907).</span>
11. <span id="cite_note-11">[↑](#cite_ref-11) [Benoit Mandelbrot](https://en.wikipedia.org/wiki/Benoit_Mandelbrot) (February 1999). ["How Fractals Can Explain What's Wrong with Wall Street"](https://www.scientificamerican.com/article/multifractals-explain-wall-street/). *Scientific American*.</span>
12. <span id="cite_note-12">[↑](#cite_ref-12) Campbell, Lo and MacKinlay (1991) "[Econometrics](https://en.wikipedia.org/wiki/Econometrics) of Financial Markets ", Princeton University Press! [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0691043012](https://en.wikipedia.org/wiki/Special:BookSources/978-0691043012)</span>
13. <span id="cite_note-13">[↑](#cite_ref-13) Rushton, Brian (2013). "Subdivision rules for special cubulated groups". [arXiv](https://en.wikipedia.org/wiki/ArXiv_(identifier)):[1307.1788](https://arxiv.org/abs/1307.1788) \[[math.GT](https://arxiv.org/archive/math.GT)\].</span>
14. <span id="cite_note-14">[↑](#cite_ref-14) Salazar, Munera; Eduardo, Luis (1 July 2016). ["Self-Similarity of Space Filling Curves"](https://repository.icesi.edu.co/items/5f9b8cea-4787-7785-e053-2cc003c84dc5). *Universidad ICESI*. [Archived](https://web.archive.org/web/20250313193207/https://repository.icesi.edu.co/items/5f9b8cea-4787-7785-e053-2cc003c84dc5) from the original on 13 March 2025. Retrieved 13 March 2025.</span>
15. <span id="cite_note-15">[↑](#cite_ref-15) Foote, Jonathan (30 October 1999). "Visualizing music and audio using self-similarity". [*Proceedings of the seventh ACM international conference on Multimedia (Part 1)*](http://musicweb.ucsd.edu/~sdubnov/CATbox/Reader/p77-foote.pdf) (PDF). pp. 77–80. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/319463.319472](https://doi.org/10.1145%2F319463.319472). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1581131512](https://en.wikipedia.org/wiki/Special:BookSources/978-1581131512). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [3329298](https://api.semanticscholar.org/CorpusID:3329298). [Archived](https://web.archive.org/web/20170809032554/http://musicweb.ucsd.edu/~sdubnov/CATbox/Reader/p77-foote.pdf) (PDF) from the original on 9 August 2017.</span>
16. <span id="cite_note-16">[↑](#cite_ref-16) Pareyon, Gabriel (April 2011). [*On Musical Self-Similarity: Intersemiosis as Synecdoche and Analogy*](https://web.archive.org/web/20170208034152/https://tuhat.helsinki.fi/portal/files/15216101/Pareyon_Dissertation.pdf) (PDF). International Semiotics Institute at Imatra; Semiotic Society of Finland. p. 240. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-952-5431-32-2](https://en.wikipedia.org/wiki/Special:BookSources/978-952-5431-32-2). Archived from [the original](https://tuhat.helsinki.fi/portal/files/15216101/Pareyon_Dissertation.pdf) (PDF) on 8 February 2017. Retrieved 30 July 2018. (Also see [Google Books](https://books.google.com/books?id=xQIynayPqMQC&pg=PA240&lpg=PA240&focus=viewport&vq=%221/f+noise+substantially+as+a+temporal+phenomenon%22))</span>

## External links

- ["Copperplate Chevrons"](http://www.ericbigas.com/fractals/cc) — a self-similar fractal zoom movie
- ["Self-Similarity"](http://pi.314159.ru/longlist.htm) — New articles about Self-Similarity. Waltz Algorithm

### Self-affinity

- Mandelbrot, Benoit B. (1985). ["Self-affinity and fractal dimension"](http://users.math.yale.edu/mandelbrot/web_pdfs/112selfAffinity.pdf) (PDF). *Physica Scripta*. **32** (4): 257–260. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1985PhyS...32..257M](https://scixplorer.org/abs/1985PhyS...32..257M). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1088/0031-8949/32/4/001](https://doi.org/10.1088%2F0031-8949%2F32%2F4%2F001). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [250815596](https://api.semanticscholar.org/CorpusID:250815596).
- Sapozhnikov, Victor; Foufoula-Georgiou, Efi (May 1996). ["Self-Affinity in Braided Rivers"](http://efi.eng.uci.edu/papers/efg_023.pdf) (PDF). *Water Resources Research*. **32** (5): 1429–1439. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1996WRR....32.1429S](https://scixplorer.org/abs/1996WRR....32.1429S). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1029/96wr00490](https://doi.org/10.1029%2F96wr00490). [Archived](https://web.archive.org/web/20180730230931/http://efi.eng.uci.edu/papers/efg_023.pdf) (PDF) from the original on 30 July 2018. Retrieved 30 July 2018.
- Benoît B. Mandelbrot (2002). *Gaussian Self-Affinity and Fractals: Globality, the Earth, 1/F Noise, and R/S*. Springer. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0387989938](https://en.wikipedia.org/wiki/Special:BookSources/978-0387989938).
