# What to do before publishing this repository

**1. Start with your original project.** In VS Code, open Explorer and find your original `.py`, `.ipynb`, configuration, dependency and validation files. Make a separate **copy** of shareable files. Keep your frozen research archive unchanged.

**2. Identify the important pieces.** Include the main pipeline entry point, the actual scientific modeling modules it imports, the frozen configuration, the analysis/plot scripts, and the tests or validation scripts. Keep original names and provenance.

**3. Record dependencies truthfully.** If you have an actual `requirements.txt`, `pyproject.toml`, or environment lock file, include it. Otherwise extract the genuine dependencies and versions from the program, and test them before publishing an installation command. Do not manufacture a fully executable example.

**4. Protect privacy and storage.** Check for credentials and tokens, `.env` files, names/addresses, personal correspondence, absolute home-directory paths, private shared files, and embargoed data. Do not publish the full research paper without checking its cover page for personal address information. Do not upload large raw TESS `.fits` archives or multi-gigabyte staging material; link to the publicly available archives instead.

**5. Validate documentation.** Compare all numbers against the frozen primary results and label the exploratory case series as post-primary. Do not adjust frozen code to make the public repository look neater or more successful.

**6. Verify accessibility.** Once the full source code is reviewed and uploaded, open the repository in a signed-out browser window; check that `README.md` appears on the front page, figures open, and source files are visible. Then paste the repository URL into RSI 3.2.

**7. Claim only what is available.** If users cannot run the pipeline without specific external services/assets or unavailable data, document those prerequisites clearly. Do not claim that this starter archive alone contains a working executable.

**GitHub web workflow:** Create a new empty repository, then upload the *uncompressed contents* of this folder and your original source files. A ZIP file uploaded as a single blob will not display as a browsable source tree.
