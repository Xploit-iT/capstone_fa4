import unittest
import uuid

import job_status


class JobStatusTest(unittest.TestCase):
    def setUp(self):
        self.job_id = str(uuid.uuid4())
        job_status.create_job(self.job_id, "invoice.pdf", 1024)

    def test_records_completed_steps_and_failed_step(self):
        job_status.mark_upload_complete(self.job_id)
        with job_status.job_context(self.job_id):
            job_status.start_step("extract")
            job_status.complete_step("extract")
            job_status.start_step("translate")
            job_status.fail_step("translate", "translation unavailable")

        job = job_status.get_job(self.job_id)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["failed_step"], "translate")
        self.assertEqual(job["completed_steps"], ["upload", "extract"])
        self.assertEqual(job["error"], "translation unavailable")

    def test_completed_job_has_every_pipeline_step(self):
        job_status.mark_upload_complete(self.job_id)
        job_status.mark_completed(self.job_id, "invoice-123")

        job = job_status.get_job(self.job_id)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["invoice_id"], "invoice-123")
        self.assertEqual(job["completed_steps"], list(job_status.STEPS))


if __name__ == "__main__":
    unittest.main()
