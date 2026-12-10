# Authorship and Acknowledgments

## My Role in the Research

This project grew out of my interest in exoplanet detection and how seemingly small uncertainties in astronomical measurements can affect what we conclude about distant planets. I developed the research questions and experimental approach, focusing on two problems: how changes in stellar positions between catalog and observation epochs affect modeled TESS photometric contamination, and how to account for neighboring stars whose astrometric information is incomplete.

I was responsible for developing and refining the scientific methodology, conducting the computational investigation, evaluating the results, and drawing conclusions from the findings. A major part of my work involved developing, implementing, testing, and debugging the Python workflow used to combine astronomical catalogs, model stellar contributions to TESS photometric apertures, calculate contamination estimates, and evaluate uncertainty.

One important methodological decision was to hold the stellar inventory, brightness measurements, photometric aperture, and instrument model constant when comparing reference-epoch and observation-epoch positions. I also chose to handle stars with insufficient astrometric information through conservative mathematical bounds instead of assuming that they were stationary.

I took particular responsibility for interpreting the results, including the unexpectedly weak negative correlation in the primary analysis. Rather than treating that result as evidence for the mechanism I initially expected, I examined its limitations and developed a separate exploratory investigation of neighboring-star geometry.

## Mentorship and Technical Assistance

I received guidance from my research mentor, **William Green of IBM**, especially when working through challenging aspects of Python programming, numerical implementation, and debugging. We worked together on parts of the software and computational calculations, and his feedback helped me develop a better understanding of how to approach complicated programming problems systematically.

My science research teacher, **Daniel Burgo**, also supported the project through research planning, literature review, and feedback on my scientific writing.

Although I received this assistance, I directed the research questions and experimental design, worked extensively on the computational investigation, and was responsible for evaluating and interpreting the scientific findings.

## External Data and Software

The project used publicly available astronomical data and calibration resources from the **NASA Exoplanet Archive, TESS/MAST, the TESS Input Catalog, Gaia DR2, and official TESS pixel response function files**.

The computational work also relied on established open-source Python libraries, including Astropy, Astroquery, NumPy, pandas, SciPy, and Matplotlib. These datasets, calibration products, and software libraries were developed by their respective scientific teams and contributors.

## Scope of This Repository

This repository presents selected original Python modules, scientific tests, figures, and documentation from my research. It is intended to provide a view of the computational methods and validation work behind the project, rather than serve as a complete standalone reproduction of the entire analysis. The full processing pipeline, external datasets, and complete testing environment are not included.

The primary research followed a frozen scientific methodology, while the later exploratory geometry investigation is documented separately. No results from the exploratory analysis are presented as though they were part of the original preregistered statistical test.
