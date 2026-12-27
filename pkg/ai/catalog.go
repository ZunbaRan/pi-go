package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
)

const maxCatalogBytes = 32 << 20

// GetJSON fetches a provider's JSON resource, such as its model catalog, into out. A nil client
// uses NewHTTPClient.
func GetJSON(ctx context.Context, client *http.Client, provider, url string, header http.Header, out any) error {
	if client == nil {
		client = NewHTTPClient()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	if header != nil {
		req.Header = header.Clone()
	}
	req.Header.Set("Accept", "application/json")
	if req.Header.Get("User-Agent") == "" {
		req.Header.Set("User-Agent", UserAgent)
	}
	resp, err := DoWithKeys(client, req)
	if err != nil {
		return fmt.Errorf("%s network error: %w", provider, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxCatalogBytes))
	if err != nil {
		return fmt.Errorf("%s network error: %w", provider, err)
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return errors.New(FormatHTTPError(provider, resp.StatusCode, body))
	}
	if err := json.Unmarshal(body, out); err != nil {
		return fmt.Errorf("%s returned invalid JSON: %w", provider, err)
	}
	return nil
}
