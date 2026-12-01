import {
  ClockCounterClockwise,
  Compass,
  Cpu,
  LockKey,
  LockKeyOpen,
  MagnifyingGlass,
  Ranking,
} from '@phosphor-icons/react';
import type { SessionRecord } from '@shared/types';
import type { GpuDeviceTelemetry } from '../webgpu/gpu-context';

export type TopView = 'catalog' | 'portal' | 'trainer' | 'arena';

interface NavbarProps {
  activeView: TopView;
  onNavigate: (view: TopView) => void;
  onOpenCommandPalette: () => void;
  activeSession: SessionRecord | null;
  gpuTelemetry: GpuDeviceTelemetry | null;
}

export function Navbar({
  activeView,
  onNavigate,
  onOpenCommandPalette,
  activeSession,
  gpuTelemetry,
}: NavbarProps) {
  return (
    <header className="sticky top-0 z-40 h-16 border-b border-line bg-bg/90 backdrop-blur-md">
      <div className="mx-auto flex h-full max-w-[1440px] items-center justify-between px-6">
        <div className="flex items-center gap-6">
          <button
            type="button"
            onClick={() => onNavigate('catalog')}
            className="flex items-center gap-2.5 text-left transition-opacity hover:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-md border border-line bg-surface text-accent">
              <ClockCounterClockwise size={16} weight="bold" />
            </span>
            <span className="font-mono text-sm font-medium tracking-tight text-ink">
              epochal.math
            </span>
          </button>

          <nav aria-label="Primary navigation" className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => onNavigate('catalog')}
              className={`flex h-9 items-center gap-1.5 rounded-md px-3 text-sm transition-colors ${
                activeView === 'catalog'
                  ? 'border border-line bg-surface font-medium text-ink'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              <Compass size={15} />
              <span>Portals</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('portal')}
              disabled={!activeSession}
              className={`flex h-9 items-center gap-1.5 rounded-md px-3 text-sm transition-colors disabled:opacity-40 ${
                activeView === 'portal'
                  ? 'border border-line bg-surface font-medium text-ink'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              {activeSession?.unlocked ? (
                <LockKeyOpen size={15} className="text-verified" />
              ) : (
                <LockKey size={15} />
              )}
              <span>Sandbox</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('trainer')}
              className={`flex h-9 items-center gap-1.5 rounded-md px-3 text-sm transition-colors ${
                activeView === 'trainer'
                  ? 'border border-line bg-surface font-medium text-ink'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              <Cpu size={15} />
              <span>WebGPU Lab</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('arena')}
              className={`flex h-9 items-center gap-1.5 rounded-md px-3 text-sm transition-colors ${
                activeView === 'arena'
                  ? 'border border-line bg-surface font-medium text-ink'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              <Ranking size={15} />
              <span>Arena</span>
            </button>
          </nav>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenCommandPalette}
            className="hidden h-8 items-center gap-2 rounded-md border border-line bg-surface px-2.5 font-mono text-xs text-muted transition-colors hover:border-ink hover:text-ink sm:flex"
          >
            <MagnifyingGlass size={13} />
            <span>Jump</span>
            <kbd className="rounded bg-bg px-1.5 py-0.5 text-[10px] text-ink-soft">Ctrl K</kbd>
          </button>

          {activeSession && (
            <div className="hidden items-center gap-2 rounded-md border border-line bg-surface px-3 py-1.5 font-mono text-xs text-ink-soft md:flex tabular-nums">
              <span
                className={`h-2 w-2 rounded-full ${
                  activeSession.unlocked ? 'bg-verified' : 'bg-amber'
                }`}
              />
              <span>{activeSession.cutoffYear}</span>
              {activeSession.isomorphMode && (
                <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[10px] text-accent">
                  ISO
                </span>
              )}
              <span className="text-line">|</span>
              <span>{activeSession.unlocked ? 'UNLOCKED' : 'SEALED'}</span>
            </div>
          )}

          <div className="hidden items-center gap-2 rounded-md border border-line bg-surface px-3 py-1.5 font-mono text-xs text-ink-soft lg:flex">
            <span
              className={`h-2 w-2 rounded-full ${
                gpuTelemetry?.backend === 'webgpu' ? 'bg-accent' : 'bg-muted'
              }`}
            />
            <span>
              {gpuTelemetry?.backend === 'webgpu'
                ? `WebGPU${gpuTelemetry.supportsF16 ? ' f16' : ''}`
                : 'CPU Fallback'}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
