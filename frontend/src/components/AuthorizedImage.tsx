import React, { useEffect, useState } from 'react';
import { useOptionalAuth } from '../context/AuthContext';
import { authFetch, buildApiUrl, getAuthToken, isProtectedApiUrl } from '../lib/api';

export interface AuthorizedImageProps
  extends Omit<React.ImgHTMLAttributes<HTMLImageElement>, 'src'> {
  src?: string | null;
  fallback?: React.ReactNode;
}

export const AuthorizedImage = React.forwardRef<HTMLImageElement, AuthorizedImageProps>(
  function AuthorizedImage({ src, alt = '', className, fallback, onError, ...rest }, ref) {
    const auth = useOptionalAuth();
    const token = auth?.token ?? getAuthToken();

    const resolvedInput = src ? buildApiUrl(src) : '';
    const isProtected = Boolean(resolvedInput && isProtectedApiUrl(resolvedInput));

    const [blobUrl, setBlobUrl] = useState<string | null>(null);
    const [failed, setFailed] = useState(false);

    useEffect(() => {
      if (!resolvedInput || !isProtected) {
        setBlobUrl(null);
        setFailed(false);
        return;
      }

      if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
        setBlobUrl(null);
        setFailed(true);
        return;
      }

      const controller = new AbortController();
      let createdUrl: string | null = null;
      setFailed(false);
      setBlobUrl(null);

      authFetch(resolvedInput, { signal: controller.signal })
        .then(async (res) => {
          if (!res.ok) {
            throw new Error(`Image request failed with HTTP ${res.status}`);
          }
          return res.blob();
        })
        .then((blob) => {
          if (controller.signal.aborted) return;
          createdUrl = URL.createObjectURL(blob);
          setBlobUrl(createdUrl);
        })
        .catch((err) => {
          if ((err as Error).name === 'AbortError' || controller.signal.aborted) return;
          setFailed(true);
        });

      return () => {
        controller.abort();
        if (createdUrl && typeof URL.revokeObjectURL === 'function') {
          URL.revokeObjectURL(createdUrl);
        }
      };
    }, [resolvedInput, isProtected, token]);

    if (!resolvedInput) {
      return null;
    }

    if (!isProtected) {
      return (
        <img
          ref={ref}
          src={resolvedInput}
          alt={alt}
          className={className}
          onError={onError}
          {...rest}
        />
      );
    }

    if (failed) {
      if (fallback) {
        return <>{fallback}</>;
      }
      return (
        <div
          role="img"
          aria-label={alt}
          className={`flex items-center justify-center bg-[var(--rg-bg)] text-center text-xs text-[var(--rg-secondary)] ${
            className ?? ''
          }`}
        >
          <span>Image unavailable</span>
        </div>
      );
    }

    if (!blobUrl) {
      return (
        <div
          role="img"
          aria-label={alt}
          aria-busy="true"
          className={`animate-pulse bg-[var(--rg-bg)] ${className ?? ''}`}
        />
      );
    }

    return (
      <img
        ref={ref}
        src={blobUrl}
        alt={alt}
        className={className}
        onError={onError}
        {...rest}
      />
    );
  },
);
