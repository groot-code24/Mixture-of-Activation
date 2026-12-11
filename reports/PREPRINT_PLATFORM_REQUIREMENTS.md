# Preprint and repository platform requirements: Zenodo, IndiaRxiv, TechRxiv

**Prepared:** 2026-12-12, for the authors. All sources were accessed on **2026-12-12**. Quotes are copied from the
pages as fetched. Requirements change: re-check each page on the day of submission.

**Verification status**

| Platform | Status |
|---|---|
| Zenodo | Verified from the official help pages and policies |
| IndiaRxiv | Verified from the official pages, but the pages contradict each other (see below) |
| TechRxiv | **Not verified.** techrxiv.org and techrxiv.figshare.com returned HTTP 403 to automated access. Only IEEE pages and search-engine excerpts could be read. The authors must read TechRxiv's current guidelines in a browser before submitting. |

The three platforms do **not** have the same requirements.

## 1. Requirements by platform

| Requirement | Zenodo | IndiaRxiv | TechRxiv |
|---|---|---|---|
| **Accepting submissions** | Yes | Yes, on the new host. The announcement of 18-10-2026 says "IndiaRxiv has a new home: https://indiarxiv.org/index.php/ops", with "Login or Register to make a submission". The **old host** (ops.iihr.res.in) says "This server is not accepting submissions at this time". | Not verified |
| **Scope** | "All fields of research. All types of research artifacts." | "preprints (first drafts of scholarly works) written by Indian researchers"; moderated, "not a self-publishing platform". **Authors to confirm eligibility.** | IEEE describes it as "a free, publicly accessible repository for unpublished research in electrical engineering, computer science, and related technology" (IEEE Innovate). The paper fits the subject scope. |
| **Prior posting** | No rule against it. Policy: "content found to already have an external DOI will have the Zenodo DOI invalidated and the record updated to indicate the original external DOI." | Checklist: "This submission has not been previously posted." **Conflicts with posting on Zenodo or TechRxiv first.** | IEEE: posting on a preprint server "does not count as prior publication". TechRxiv's own rule on posting elsewhere: not verified. |
| **Author metadata** | Creators are required: family and given names; optional ORCID, affiliation (ROR) and role. "Creators are listed in the academic citation." | Registration with names and e-mail (privacy statement); "All authors identified on the preprint must consent to be identified as an author." | Not verified |
| **Author contributions** | Not required | Former-host guidelines: "The contributions of all authors and conflict of interest statements are included explicitly and in specific sections." The new-host guidelines do not repeat this; **include it anyway.** | Not verified |
| **AI disclosure** | No depositor requirement. The AI Usage Notice (rev. 31-07-2026) covers only Zenodo's own use of AI. | Not stated. The checklist requires that "the preparation of the manuscript followed the ethical norms of scientific communication" (former host). | Not verified for TechRxiv. For IEEE publications, AI use "shall be disclosed in the acknowledgments section", identifying the AI system and the sections, with the level of use. Following this for TechRxiv is the prudent choice. A search excerpt of TechRxiv's legacy guidelines mentions rejecting submissions that use "artificial intelligence to create the content". It is unverified, but it is a **serious risk** for this AI-drafted paper; see §3. |
| **Conflict of interest** | Not required | Required in its own section (former-host guidelines) | Not verified (IEEE defines conflicts of interest for its publications) |
| **Funding statement** | Optional funding metadata field | Not stated | Not verified |
| **Copyright** | "no change of ownership is implied"; users may deposit only content "for which they possess the appropriate rights". Terms of Use v1.3: "The uploader is exclusively responsible for the content"; metadata is reusable under CC0. | "The authors own the rights to their works" | IEEE: "copyright is not transferred to the preprint server". Search excerpt (unverified): authors retain copyright; "only the author can agree to the licensing", so third-party submissions are declined. |
| **Licence** | Required field. The default is CC BY 4.0, the full SPDX list is offered, and mixed-licence uploads are allowed. "Users must specify a license for all publicly available files." | **Contradictory.** About page (both hosts): "Creative Commons Attribution 4.0 International". Former-host checklist and copyright notice: "Creative Commons Attribution-NonCommercial-ShareAlike 4.0". **Ask IndiaRxiv which applies.** | The author selects a Creative Commons licence during submission (search excerpt; which licences are offered is not verified) |
| **Third-party material** | Must not violate copyright | "authors are responsible for obtaining permission to share any material included with the preprint, such as photos, documents and datasets" | Search excerpt: permission is needed to reuse copyrighted material |
| **Format** | Any; up to 100 files and 50 GB per record | Former host: Word, OpenOffice, RTF or PDF; single-spaced; 12-point font; figures in the text; APA style; URLs for references. New host: references checked, tables and figures numbered. | Not verified |
| **Moderation and review** | None. Content outside scope is removed. | Moderated | Moderated; not peer reviewed (search excerpt) |
| **Changes after posting** | Files can be changed for 45 days after publishing; afterwards, a new version. Records can be withdrawn to a tombstone page. | "it will be withdrawn upon retraction" | Search excerpt: posted preprints are not removed but can be marked "withdrawn" |
| **Identifier** | A DOI is minted on publish and can be reserved in advance | Not stated. A posted preprint observed on the old host carries a Zenodo DOI. | Not verified |

## 2. Consequences for this project

1. **Release sequence.** IndiaRxiv requires "not previously posted". Zenodo invalidates its DOI for content that
   already has an external DOI. A sequence that satisfies both:
   - **Zenodo** for the **software and data snapshot**: GitHub release `d746d69` or later. This is a different
     object from the paper, so it gets its own DOI.
   - **One preprint server** for the **paper**, with the Zenodo DOI cited in the paper.
   - If both IndiaRxiv and TechRxiv are wanted, submit to IndiaRxiv first, and check TechRxiv's rule on prior
     posting.
   
   **BLOCKED:** the authors choose which servers to use and in what order.
2. **Zenodo file limit.** The repository holds 5,302 tracked files, about 1.9 GiB, against a limit of 100 files per
   record. Use the GitHub–Zenodo release integration, which archives the repository as one ZIP, or upload a ZIP
   built from `git archive`. The 50 GB size limit is not an issue.
3. **Resource types.** Zenodo recommends splitting mixed uploads when each part is significant. Suggested:
   - one Software record (code, with the results as part of the repository snapshot), licence MIT;
   - one Dataset record (`results/` outputs), licence as decided in the licence matrix, row 5;
   - optionally one Publication/Preprint record for the paper, but only if it is not also posted with a DOI on a
     preprint server.
4. **IndiaRxiv format.** The PDF uses about 10.6-point type and author–year references in a near-APA form. The
   former-host guidelines ask for 12-point, single-spaced text in APA style. Whether the new host enforces this is
   not stated. Confirm with IndiaRxiv, or prepare a 12-point variant.
5. **AI disclosure placement.** Put the AI statement in a section titled **"Acknowledgments and AI assistance"**, or
   keep "Declarations" with an Acknowledgments heading. Name the system (Claude, Anthropic; Claude Opus 5.5 as
   recorded), the sections concerned (all of them), and the level of use. This meets the IEEE rule and is
   acceptable on the other two platforms. Draft text: `reports/FINAL_AUTHOR_DECLARATIONS.md` §2.1.
6. **TechRxiv risk.** If TechRxiv rejects "the use of artificial intelligence to create the content", this paper
   may not be eligible there however fully it is disclosed: the text, code and analyses were largely produced by an
   AI assistant. Check before submitting, and do not soften the disclosure to pass moderation.

## 3. Sources (all accessed 2026-12-12)

**Zenodo (official)**
- Licenses and rights: https://help.zenodo.org/docs/deposit/describe-records/licenses/
- Create new upload: https://help.zenodo.org/docs/deposit/create-new-upload/
- Resource types: https://help.zenodo.org/docs/deposit/describe-records/resource-type/
- Creators: https://help.zenodo.org/docs/deposit/describe-records/creators/
- General Policies v1.0: https://about.zenodo.org/policies/
- Terms of use: https://about.zenodo.org/terms/
- AI Usage Notice v1.0, last revision 31-07-2026: https://about.zenodo.org/ai-usage-notice/

**IndiaRxiv (official)**
- New host: https://indiarxiv.org/index.php/ops, https://indiarxiv.org/index.php/ops/about/submissions,
  https://indiarxiv.org/index.php/ops/about
- Former host (still online): https://ops.iihr.res.in/index.php/IndiaRxiv/about/submissions,
  https://ops.iihr.res.in/index.php/IndiaRxiv/about, https://ops.iihr.res.in/index.php/IndiaRxiv/announcement
  (announcement "IndiaRxiv has a new home", 18-10-2026)

**TechRxiv and IEEE**
- Not readable (HTTP 403): https://www.techrxiv.org/, https://techrxiv.figshare.com/f/submission-guidelines,
  https://techrxiv.figshare.com/f/faqs. The statements marked "search excerpt" come from search-engine summaries of
  these pages, not from the pages themselves.
- IEEE, AI-generated text guidelines (16 April 2024):
  https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/
- IEEE Author Center, submission and peer review policies (AI and conflicts of interest):
  https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/
- IEEE Editor Portal, preprint posting: https://editor-portal.ieee.org/publishing-workflow/after-article-acceptance/
- IEEE Innovate, TechRxiv description: https://innovate.ieee.org/techrxiv/
