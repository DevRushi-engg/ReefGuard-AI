import React, { useEffect, useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import {
  Activity,
  BookOpen,
  FlaskConical,
  History,
  LayoutDashboard,
  LogOut,
  Map as MapIcon,
  Menu,
  PlusCircle,
  Shield,
  Users,
  Waves,
  X,
} from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import { ModelStatusBadge } from './StatusBadge';

const BASE_NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/analysis/new', label: 'New survey', icon: PlusCircle, end: false },
  { to: '/map', label: 'Reef map', icon: MapIcon, end: false },
  { to: '/climate', label: 'Climate', icon: Activity, end: false },
  { to: '/history', label: 'History', icon: History, end: false },
  { to: '/research', label: 'Research & Gates', icon: FlaskConical, end: false },
  { to: '/about', label: 'Methodology', icon: BookOpen, end: false },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { health, regions, selectedRegionId, setSelectedRegionId } = useAppContext();
  const { user, isAdmin, logout } = useAuth();
  const navigate = useNavigate();

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileMenuOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileMenuOpen]);

  const navItems = isAdmin
    ? [...BASE_NAV_ITEMS, { to: '/admin/users', label: 'Admin Users', icon: Users, end: false }]
    : BASE_NAV_ITEMS;

  const handleLogout = async () => {
    setMobileMenuOpen(false);
    await logout();
    navigate('/login', { replace: true });
  };

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#102D43] text-[#E0ECF2]">
      <div className="flex h-16 items-center justify-between border-b border-white/10 px-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#087F83] text-white">
            <Waves className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">ReefGuard AI</div>
            <div className="text-[11px] text-[#E0ECF2]/75">Marine Ops Console</div>
          </div>
        </div>
        <button
          type="button"
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-md p-2 text-[var(--rg-sidebar-ink)] hover:bg-white/10 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-label="Close navigation menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-3 py-4">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => setMobileMenuOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-[#087F83] text-white'
                    : 'text-[#E0ECF2] hover:bg-white/10 hover:text-white'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-white/10 p-4 text-xs text-[#E0ECF2]/80">
        <p className="font-medium text-white">Experimental Prototype</p>
        <p className="mt-1 leading-relaxed">
          Hard-coral patch classifier (AGPL-3.0) + NOAA CRW 5 km virtual stations. Not an official
          ecological diagnosis.
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#F4F7FA] text-[#172D3B]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-[#087F83] focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:text-white"
      >
        Skip to main content
      </a>

      {/* Desktop 224px Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-56 lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-50 w-64 max-w-[80vw]">{sidebarContent}</div>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-h-screen min-w-0 flex-col lg:pl-56">
        <header className="sticky top-0 z-20 border-b border-[#DCE5EB] bg-white">
          <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-md border border-[var(--rg-border)] bg-[var(--rg-surface)] p-2 text-[var(--rg-ink)] hover:bg-[var(--rg-bg)] lg:hidden"
                aria-label="Open navigation menu"
                aria-expanded={mobileMenuOpen}
              >
                <Menu className="h-5 w-5" />
              </button>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-base font-semibold text-[#172D3B] lg:hidden">
                  ReefGuard AI
                </span>
                <span className="inline-flex items-center rounded-full border border-[#DCE5EB] bg-[#F4F7FA] px-2.5 py-0.5 text-xs font-medium text-[#526879]">
                  Local prototype
                </span>
                {health && <ModelStatusBadge status={health.model.status} />}
                {health?.db.status === 'unavailable' && (
                  <span className="inline-flex items-center rounded-full border border-red-200 bg-[#FDF2F2] px-2.5 py-0.5 text-xs font-medium text-[#AD3737]">
                    DB unavailable
                  </span>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-2">
                <label
                  htmlFor="global-region-switcher"
                  className="text-xs font-medium text-[#526879]"
                >
                  Monitoring region
                </label>
                <select
                  id="global-region-switcher"
                  value={selectedRegionId}
                  onChange={(e) => setSelectedRegionId(e.target.value)}
                  disabled={regions.length === 0}
                  className="max-w-[200px] rounded-md border border-[#DCE5EB] bg-white px-2.5 py-1.5 text-sm text-[#172D3B] focus:border-[#087F83] disabled:opacity-60"
                >
                  {regions.length === 0 ? (
                    <option value="">Loading regions…</option>
                  ) : (
                    regions.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name}
                      </option>
                    ))
                  )}
                </select>
              </div>

              {user && (
                <div className="flex flex-wrap items-center gap-2 sm:border-l sm:border-[var(--rg-border)] sm:pl-3">
                  <div className="flex items-center gap-1.5 text-xs">
                    <span className="max-w-[150px] truncate font-medium text-[var(--rg-ink)]" title={user.email}>
                      {user.fullName || user.email}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[11px] font-semibold ${
                        isAdmin
                          ? 'border-[#087F83]/30 bg-teal-50 text-[#087F83]'
                          : 'border-[var(--rg-border)] bg-[var(--rg-bg)] text-[var(--rg-muted)]'
                      }`}
                    >
                      {isAdmin && <Shield className="h-3 w-3" aria-hidden="true" />}
                      {user.role}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleLogout()}
                    className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border)] bg-[var(--rg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--rg-ink)] hover:bg-[var(--rg-bg)]"
                  >
                    <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                    Logout
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main id="main-content" className="mx-auto w-full min-w-0 max-w-[1400px] flex-1 px-4 py-6 sm:px-6">
          {children}
        </main>
      </div>
    </div>
  );
}
