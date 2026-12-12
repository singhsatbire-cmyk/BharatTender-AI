
import streamlit as st
from pathlib import Path
import pandas as pd

from src.pipeline import (
    extract_pdf_pages,
    extract_excel_pages,
    chunk_pages,
    keyword_search,
    semantic_search,
    gemini_answer,
    extract_structured_fields,
    assess_profile,
    assess_similar_work_eligibility
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BharatTender AI | Group C-10",
    page_icon="📑",
    layout="wide"
)

st.title("🇮🇳 BharatTender AI")

st.caption(
    "Government Tender Intelligence & MSME Decision Support | Group C-10"
)

st.warning(
    "Decision-support prototype only. Verify every requirement against "
    "the latest official tender document and corrigenda. "
    "This system does not provide legal eligibility certification."
)


# --------------------------------------------------
# SIDEBAR CONFIGURATION
# --------------------------------------------------

with st.sidebar:
    st.header("Configuration")

    mode = st.selectbox(
        "Retrieval method",
        [
            "Keyword (TF-IDF)",
            "Semantic (Sentence Transformers)"
        ]
    )

    st.caption(
        "Semantic mode downloads a pretrained embedding model "
        "on first use."
    )

    api_key = st.text_input(
        "Gemini API key (optional)",
        type="password"
    )

    st.caption(
        "The key is used only for this session. "
        "Do not share screenshots containing secrets."
    )


# --------------------------------------------------
# DOCUMENT UPLOAD AND PROCESSING
# --------------------------------------------------

uploads = st.file_uploader(
    "Upload tender PDFs and Excel BOQ files",
    type=["pdf", "xls", "xlsx"],
    accept_multiple_files=True
)

all_chunks = []
document_pages = {}

for uploaded_file in uploads or []:

    output_path = Path("outputs") / uploaded_file.name
    output_path.parent.mkdir(exist_ok=True)

    output_path.write_bytes(uploaded_file.getvalue())

    extension = output_path.suffix.lower()

    if extension == ".pdf":
        pages = extract_pdf_pages(output_path)

    elif extension in [".xls", ".xlsx"]:
        pages = extract_excel_pages(output_path)

    else:
        st.warning(f"Unsupported file: {uploaded_file.name}")
        continue

    document_pages[uploaded_file.name] = pages

    chunks = chunk_pages(
        pages,
        filename=uploaded_file.name
    )

    all_chunks.extend(chunks)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

if all_chunks:

    st.success(
        f"Extracted {len(all_chunks)} text chunks "
        f"from {len(uploads)} document(s)."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Tender Q&A",
            "Structured extraction",
            "MSME assessment",
            "Document preview"
        ]
    )


    # ==================================================
    # TAB 1: TENDER Q&A
    # ==================================================

    with tab1:

        st.header("Tender Intelligence and Q&A")

        st.write(
            "Ask questions about the uploaded government tender. "
            "The system retrieves relevant document passages."
        )

        question = st.text_input(
            "Ask a question about the uploaded tender"
        )

        if st.button(
            "Search and answer",
            disabled=not question
        ):

            try:

                if mode.startswith("Keyword"):

                    hits = keyword_search(
                        question,
                        all_chunks,
                        5
                    )

                else:

                    hits = semantic_search(
                        question,
                        all_chunks,
                        5
                    )

                st.subheader("Retrieved evidence")

                if not hits:

                    st.info(
                        "No relevant passages were found. "
                        "Try different keywords."
                    )

                for hit in hits:

                    with st.expander(
                        f"{hit['source']} | Page {hit['page']} "
                        f"| Score {hit['score']:.3f}"
                    ):

                        st.write(hit["text"])

                if api_key and hits:

                    st.subheader("Grounded AI answer")

                    answer = gemini_answer(
                        question,
                        hits,
                        api_key
                    )

                    st.write(answer)

                elif not api_key:

                    st.info(
                        "Add your Gemini API key in the sidebar "
                        "to generate an AI answer. "
                        "Retrieved evidence remains available above."
                    )

            except Exception as error:

                st.error(
                    f"Retrieval error: {error}"
                )


    # ==================================================
    # TAB 2: STRUCTURED EXTRACTION
    # ==================================================

    with tab2:

        st.header("Structured Tender Extraction")

        st.write(
            "Extract important tender information into "
            "a structured format using Gemini."
        )

        if st.button("Extract tender fields"):

            if not api_key:

                st.warning(
                    "Enter your Gemini API key in the sidebar first."
                )

            else:

                full_text = "\n".join(
                    f"[Page {page['page']}] {page['text']}"
                    for filename, pages in document_pages.items()
                    for page in pages
                )

                with st.spinner(
                    "Extracting tender information..."
                ):

                    try:

                        extracted_data = extract_structured_fields(
                            full_text,
                            api_key
                        )

                        st.session_state["extracted_data"] = extracted_data

                    except Exception as error:

                        st.error(
                            f"Extraction error: {error}"
                        )

        if "extracted_data" in st.session_state:

            st.subheader("Extracted tender information")

            st.json(
                st.session_state["extracted_data"]
            )

            st.download_button(
                "Download extraction JSON",
                data=pd.Series(
                    st.session_state["extracted_data"]
                ).to_json(indent=2),
                file_name="tender_extraction.json",
                mime="application/json"
            )


    # ==================================================
    # TAB 3: MSME ASSESSMENT
    # ==================================================

    with tab3:

        st.header("MSME Eligibility and Compliance Assessment")

        st.write(
            "Compare an MSME's business information, completed "
            "similar works and supporting documents against "
            "the selected tender requirements."
        )


        # ----------------------------------------------
        # SECTION A: BASIC MSME PROFILE
        # ----------------------------------------------

        st.subheader("A. Basic MSME Profile")

        st.write(
            "Enter the business profile using documented, "
            "verified figures."
        )

        col1, col2 = st.columns(2)

        with col1:

            turnover = st.number_input(
                "Annual turnover (INR)",
                min_value=0.0,
                value=0.0,
                key="basic_turnover"
            )

            experience = st.number_input(
                "Relevant experience (years)",
                min_value=0.0,
                value=0.0,
                key="basic_experience"
            )

        with col2:

            emd_capacity = st.number_input(
                "Available EMD capacity (INR)",
                min_value=0.0,
                value=0.0,
                key="basic_emd"
            )

            company = st.text_input(
                "Business name (optional)",
                key="basic_company"
            )

        st.caption(
            "Enter the minimum tender requirements only "
            "when they are explicitly stated."
        )

        col3, col4, col5 = st.columns(3)

        with col3:

            required_turnover = st.number_input(
                "Minimum turnover (INR)",
                min_value=0.0,
                value=0.0,
                key="required_turnover"
            )

        with col4:

            required_emd = st.number_input(
                "Required EMD (INR)",
                min_value=0.0,
                value=0.0,
                key="required_emd"
            )

        with col5:

            required_experience = st.number_input(
                "Minimum experience (years)",
                min_value=0.0,
                value=0.0,
                key="required_experience"
            )

        if st.button("Assess basic profile"):

            # Corrected requirements mapping:
            # EMD is passed as a nested value object.

            requirements = {
                "minimum_turnover": required_turnover or None,
                "emd_inr": (
                    {"value": required_emd}
                    if required_emd > 0
                    else None
                ),
                "minimum_experience_years": (
                    required_experience or None
                )
            }

            profile = {
                "company": company,
                "annual_turnover_inr": turnover or None,
                "emd_capacity_inr": emd_capacity or None,
                "experience_years": experience or None
            }

            basic_result = assess_profile(
                profile,
                requirements
            )

            st.subheader("Basic profile assessment")

            st.dataframe(
                pd.DataFrame(basic_result),
                use_container_width=True
            )

            st.caption(
                "Unknown means the requirement or profile information "
                "has not been provided. It is not an automatic rejection."
            )


        # ----------------------------------------------
        # SECTION B: SIMILAR WORK ELIGIBILITY
        # ----------------------------------------------

        st.divider()

        st.subheader(
            "B. FCI Similar Work Eligibility Assessment"
        )

        st.write(
            "Enter completed similar electrical maintenance "
            "projects. The system checks the three alternative "
            "experience routes in the FCI tender."
        )

        st.info(
            "Tender ECPT: ₹9,96,084 | Assessment period provisionally "
            "taken as 01-Dec-2019 to 30-Nov-2026. "
            "Verify this period against the original tender."
        )

        st.markdown(
            """
            **Tender experience routes**

            - Route A: 3 similar works, each worth at least ₹3,98,433.60.
            - Route B: 2 similar works, each worth at least ₹5,97,650.40.
            - Route C: 1 similar work worth at least ₹7,96,867.20.
            """
        )

        project_count = st.number_input(
            "Number of projects to enter",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
            key="project_count"
        )

        projects = []

        def to_bool(value):

            if value == "Yes":
                return True

            if value == "No":
                return False

            return None


        for index in range(int(project_count)):

            with st.expander(
                f"Project {index + 1}",
                expanded=True
            ):

                project_value = st.number_input(
                    f"Completed project value (INR) — Project {index + 1}",
                    min_value=0.0,
                    value=0.0,
                    key=f"project_value_{index}"
                )

                completion_date = st.text_input(
                    f"Completion date (YYYY-MM-DD) — Project {index + 1}",
                    key=f"project_date_{index}",
                    placeholder="Example: 2024-06-30"
                )

                completed = st.selectbox(
                    f"Work completed? — Project {index + 1}",
                    ["Not confirmed", "Yes", "No"],
                    key=f"project_completed_{index}"
                )

                certificate = st.selectbox(
                    f"Completion certificate available? — Project {index + 1}",
                    ["Not confirmed", "Yes", "No"],
                    key=f"project_certificate_{index}"
                )

                similar = st.selectbox(
                    f"Similar electrical repair/maintenance scope? — Project {index + 1}",
                    ["Not confirmed", "Yes", "No"],
                    key=f"project_scope_{index}"
                )

                organisation = st.selectbox(
                    f"Eligible organisation/client verified? — Project {index + 1}",
                    ["Not confirmed", "Yes", "No"],
                    key=f"project_org_{index}"
                )

                projects.append(
                    {
                        "value": project_value,
                        "completion_date": completion_date.strip() or None,
                        "completed": to_bool(completed),
                        "certificate_available": to_bool(certificate),
                        "similar_scope": to_bool(similar),
                        "eligible_organisation": to_bool(organisation)
                    }
                )

        profile_complete = st.checkbox(
            "I confirm that all relevant projects and their supporting "
            "details have been entered and checked.",
            key="project_history_complete"
        )

        if st.button(
            "Assess FCI similar work eligibility"
        ):

            result = assess_similar_work_eligibility(
                projects=projects,
                ecpt="996084",
                profile_complete=profile_complete
            )

            st.subheader("Similar work assessment result")

            st.metric(
                "Overall eligibility status",
                result["overall_status"]
            )

            col6, col7 = st.columns(2)

            with col6:

                st.metric(
                    "Qualifying projects",
                    result["qualifying_project_count"]
                )

            with col7:

                st.metric(
                    "Incomplete records",
                    result["incomplete_records"]
                )

            route_table = pd.DataFrame(
                [
                    {
                        "Route": name,
                        "Projects required": details["required_projects"],
                        "Minimum value per project (INR)": details[
                            "minimum_value_per_project_inr"
                        ],
                        "Qualifying projects found": details[
                            "qualifying_projects_found"
                        ],
                        "Assessment": details["status"]
                    }
                    for name, details in result["routes"].items()
                ]
            )

            st.subheader("Route-wise comparison")

            st.dataframe(
                route_table,
                use_container_width=True
            )

            st.subheader("Qualifying project records")

            st.json(
                result["qualifying_projects"]
            )

            st.warning(
                result["disclaimer"]
            )

            st.download_button(
                "Download eligibility assessment JSON",
                data=pd.Series(result).to_json(indent=2),
                file_name="similar_work_eligibility_assessment.json",
                mime="application/json"
            )


        # ----------------------------------------------
        # SECTION C: FCI COMPLIANCE CHECKLIST
        # ----------------------------------------------

        st.divider()

        st.subheader(
            "C. FCI Tender Compliance Checklist"
        )

        st.caption(
            "Manual evidence-based checklist. Select Yes only when "
            "the relevant document or arrangement has been verified."
        )

        compliance_items = [
            (
                "Valid A/B Grade electrical contractor licence",
                "Electrical Inspectorate licence, valid and renewed"
            ),
            (
                "PAN registration",
                "Copy of PAN card"
            ),
            (
                "GST registration",
                "Copy of GST registration certificate"
            ),
            (
                "CA turnover certificate",
                "Certificate for previous three years with UDIN; "
                "no minimum numerical turnover threshold identified"
            ),
            (
                "Qualified electrical site engineer",
                "Graduate Electrical Engineer with 2 years' experience "
                "OR Diploma Electrical Engineer with 5 years' experience"
            ),
            (
                "Licensed wireman and helper",
                "One licensed wireman and one helper on working days"
            ),
            (
                "EMD and tender fee arrangements",
                "EMD ₹20,000 and MTF tender fee ₹1,180; verify payment "
                "and portal instructions"
            ),
            (
                "Performance guarantee and security deposit",
                "Performance guarantee 5% and security deposit 5%; "
                "verify detailed clauses"
            )
        ]

        compliance_answers = []

        for index, (item, evidence) in enumerate(compliance_items):

            st.markdown(
                f"**{index + 1}. {item}**"
            )

            st.caption(evidence)

            answer = st.selectbox(
                f"Evidence status — {item}",
                ["Not confirmed", "Yes", "No"],
                key=f"compliance_{index}"
            )

            compliance_answers.append(
                {
                    "requirement": item,
                    "evidence": evidence,
                    "status": answer
                }
            )

        if st.button(
            "Generate compliance assessment"
        ):

            meets = sum(
                1 for item in compliance_answers
                if item["status"] == "Yes"
            )

            missing = sum(
                1 for item in compliance_answers
                if item["status"] == "Not confirmed"
            )

            does_not_meet = sum(
                1 for item in compliance_answers
                if item["status"] == "No"
            )

            if does_not_meet > 0:

                overall_compliance = "POTENTIAL NON-COMPLIANCE"

            elif missing > 0:

                overall_compliance = "HUMAN VERIFICATION REQUIRED"

            else:

                overall_compliance = (
                    "CHECKLIST COMPLETE — VERIFY ORIGINALS"
                )

            st.metric(
                "Compliance checklist result",
                overall_compliance
            )

            st.write(
                {
                    "Verified": meets,
                    "Not confirmed": missing,
                    "Potentially not met": does_not_meet,
                    "Total requirements": len(compliance_answers)
                }
            )

            st.dataframe(
                pd.DataFrame(compliance_answers),
                use_container_width=True
            )

            st.warning(
                "This checklist is not a legal eligibility decision. "
                "Verify all original tender clauses, payment receipts, "
                "certificates and corrigenda before submission."
            )

            st.download_button(
                "Download compliance checklist",
                data=pd.DataFrame(
                    compliance_answers
                ).to_csv(index=False),
                file_name="FCI_compliance_checklist.csv",
                mime="text/csv"
            )


    # ==================================================
    # TAB 4: DOCUMENT PREVIEW
    # ==================================================

    with tab4:

        st.header("Original Tender Document Preview")

        st.write(
            "Review extracted text from uploaded tender documents."
        )

        for filename, pages in document_pages.items():

            with st.expander(filename):

                for page in pages:

                    with st.expander(
                        f"Page {page['page']}"
                    ):

                        st.write(
                            page["text"][:4000]
                        )


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.info(
        "Upload one or more tender PDFs or Excel BOQ files to begin. "
        "The project package includes a source register "
        "and notebook workflow."
    )
