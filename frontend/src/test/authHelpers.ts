import type { StoredAuthSession } from '../lib/auth';

export const TEST_RESEARCHER_SESSION: StoredAuthSession = {
  accessToken: 'test-jwt-researcher-token',
  expiresAt: '2099-01-01T00:00:00Z',
  user: {
    id: '00000000-0000-4000-8000-000000000001',
    email: 'researcher@reefguard.test',
    fullName: 'Test Researcher',
    role: 'researcher',
    isActive: true,
    createdAt: '2026-12-01T00:00:00Z',
  },
};

export const TEST_ADMIN_SESSION: StoredAuthSession = {
  accessToken: 'test-jwt-admin-token',
  expiresAt: '2099-01-01T00:00:00Z',
  user: {
    id: '00000000-0000-4000-8000-000000000002',
    email: 'admin@reefguard.test',
    fullName: 'Test Administrator',
    role: 'administrator',
    isActive: true,
    createdAt: '2026-12-01T00:00:00Z',
  },
};
