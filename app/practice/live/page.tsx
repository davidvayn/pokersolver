import Link from 'next/link';
import { PageHeading } from '@/components/design/DesignShell';
import { LivePractice } from '@/components/practice/LivePractice';

export default function LivePracticePage() {
  return (
    <div className="practice-study pb-8">
      <PageHeading title="Live solver" meta="Postflop practice">
        <Link href="/practice" className="study-button-secondary">Back to Practice</Link>
      </PageHeading>
      <LivePractice />
    </div>
  );
}
