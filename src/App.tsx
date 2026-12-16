import { useState, type CSSProperties, type MouseEvent } from 'react';
import { CircularPlatform } from './components/CircularPlatform';
import { StagePage } from './pages/StagePage';

type ViewState = 'map' | 'entering' | 'stage' | 'leaving';

interface RevealOrigin {
  x: number;
  y: number;
}

export function App() {
  const [view, setView] = useState<ViewState>('map');
  const [origin, setOrigin] = useState<RevealOrigin>({ x: 50, y: 50 });
  const [stage1Completed, setStage1Completed] = useState(false);

  const handleOpenStage = (event: MouseEvent<HTMLButtonElement>) => {
    if (view !== 'map') return;

    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((rect.left + rect.width / 2) / window.innerWidth) * 100;
    const y = ((rect.top + rect.height / 2) / window.innerHeight) * 100;
    setOrigin({ x, y });
    setView('entering');
  };

  const handleCloseStage = () => {
    if (view !== 'stage' && view !== 'entering') return;
    setView('leaving');
  };

  const revealStyle = {
    '--origin-x': `${origin.x}%`,
    '--origin-y': `${origin.y}%`,
  } as CSSProperties;

  const showStage = view !== 'map';

  return (
    <main className="relative min-h-dvh overflow-hidden bg-[#191b1e] text-slate-100">
      <div className="flex min-h-dvh items-center justify-center p-8">
        <div className="flex flex-row items-center justify-center">
          <CircularPlatform
            ariaLabel="Tappa 1"
            variant={stage1Completed ? 'emerald' : 'slate'}
            onClick={handleOpenStage}
          />
        </div>
      </div>

      {showStage && (
        <div
          style={revealStyle}
          onAnimationEnd={(event) => {
            if (event.target !== event.currentTarget) return;
            if (view === 'entering') setView('stage');
            if (view === 'leaving') setView('map');
          }}
          className={`fixed inset-0 z-10 overflow-y-auto ${
            view === 'entering'
              ? 'animate-stage-reveal-in'
              : view === 'leaving'
                ? 'animate-stage-reveal-out'
                : ''
          }`}
        >
          <StagePage
            title="Tappa 1"
            completed={stage1Completed}
            onComplete={() => setStage1Completed(true)}
            onBack={handleCloseStage}
          />
        </div>
      )}
    </main>
  );
}

export default App;
