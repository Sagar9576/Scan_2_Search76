# Doc Trust AI — User Privacy Notice, Retention Draft & Processor Inventory (For Legal Review)

*Note: This draft is prepared for engineering alignment with India's Digital Personal Data Protection Act, 2023 (DPDP Act) and DPDP Rules, 2025. Obtain qualified legal review before public launch.*

## 1. Data Collected & Processing Purpose
- **Account Data**: Name, email address, workspace name, salted scrypt password hash, optional TOTP MFA secret, and consent timestamp.
- **Uploaded Documents & Extracted Outputs**: PDFs/images uploaded by the user, restored clean previews, searchable PDFs, extracted text/tables/fields, and vector embeddings scoped strictly to the user's organisation/account.
- **Security Audit Metadata**: Authentication events, access denials, downloads, exports, field review actions, redactions, and deletion events (excluding document text, personal identifiers, and credentials).

## 2. AI Model Training Policy
- Customer documents are **not used to train AI models by default**.
- All OCR, restoration, embedding, and search operations run locally using open-source/OS-native CPU components.

## 3. Retention & Deletion Policy
- **Standard Retention Mode**: Configurable workspace default (30 days unless deleted earlier by the user).
- **Temporary Processing Mode**: Marks retention expiry at 24 hours (`TEMP_MODE_HOURS=24`).
- **Deletion Workflow**:
  1. Document is immediately marked deletion-pending and blocked from all read/download/search routes.
  2. Uploaded files, preview PNGs, cleaned PDFs, database rows, and FAISS/BM25 vector chunks are deleted.
  3. Minimal deletion audit entry is retained without storing deleted document contents.
  4. Backup snapshots expire per operator backup schedule.

## 4. Third-Party Processor Inventory (When Deployed Manually)
- **Database / Object Storage / Hosting**: Selected by deployer (`PostgreSQL`, local disk or private S3-compatible bucket).
- **Payment Provider (Optional)**: Razorpay or configured gateway (only when live API/webhook credentials are supplied).
